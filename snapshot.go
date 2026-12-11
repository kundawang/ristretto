/*
 * SPDX-FileCopyrightText: © 2017-2025 Istari Digital, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */

package ristretto

import (
	"context"
	"errors"
	"sync"
	"time"
)

// Snapshot lifecycle errors. They are returned by the cursor methods and can be
// checked with errors.Is.
var (
	// ErrSnapshotClosed is returned after a Snapshot has been released with
	// Close. A closed snapshot is a terminal state and can never be traversed
	// or resumed again.
	ErrSnapshotClosed = errors.New("ristretto: snapshot is closed")

	// ErrSnapshotEnd is returned by Next once every key of the manifest has
	// been delivered exactly once. It marks the successful, complete end of a
	// traversal; it is not an error in the iterator sense. ForEach and Drain
	// translate it into a nil return.
	ErrSnapshotEnd = errors.New("ristretto: snapshot has no more entries")

	// ErrSnapshotCanceled is returned by Next after Cancel has been called on
	// the snapshot and before Resume clears the cancellation latch.
	ErrSnapshotCanceled = errors.New("ristretto: snapshot traversal was canceled")

	// ErrSnapshotNilCache is returned by Cache.NewSnapshot when the receiver
	// cache is nil.
	ErrSnapshotNilCache = errors.New("ristretto: cannot create a snapshot from a nil cache")
)

// SnapshotState is the deterministic lifecycle state of a Snapshot.
type SnapshotState uint8

const (
	// SnapshotActive means the manifest still has undelivered entries and the
	// cursor is usable. A snapshot that has been resumed after a cancellation
	// returns to this state.
	SnapshotActive SnapshotState = iota

	// SnapshotComplete means every manifest entry has been delivered exactly
	// once. This is the only state that represents a finished full result.
	SnapshotComplete

	// SnapshotCanceled means the most recent traversal stopped at an entry
	// boundary because the context was canceled or Cancel was called. The
	// delivered prefix is retained and the same object can be resumed.
	SnapshotCanceled

	// SnapshotClosed means Close has released the captured resources. This is
	// terminal: no further entry can be read and the state never changes.
	SnapshotClosed
)

// String returns a stable, human readable name for the state.
func (s SnapshotState) String() string {
	switch s {
	case SnapshotActive:
		return "active"
	case SnapshotComplete:
		return "complete"
	case SnapshotCanceled:
		return "canceled"
	case SnapshotClosed:
		return "closed"
	default:
		return "unknown"
	}
}

// SnapshotEntry is one position of a Snapshot manifest together with the
// generation captured for that key.
//
// Key is the manifest key in the exact order supplied to NewSnapshot. Found
// reports whether the key was present and not expired at the capture instant.
// When Found is false Value is the zero value of V; a present entry may still
// carry the zero value of V (for example an empty string), in which case Found
// is true. Expiration is the captured TTL deadline; it is the zero time for
// keys without a TTL and is populated even for entries that were already
// expired at capture, so callers can adjudicate TTL against the manifest.
//
// Values follow the same reference semantics as Cache.Get: if V is a pointer,
// slice or map, the captured entry shares the underlying value with the cache
// at capture time. Ristretto does not deep-copy values.
type SnapshotEntry[K Key, V any] struct {
	Key        K
	Value      V
	Found      bool
	Expiration time.Time
}

// Snapshot is a consistent, resumable cursor over an explicit ordered list of
// keys (the audit manifest).
//
// A Snapshot fixes one cache generation at construction: NewSnapshot resolves
// every manifest key against the sharded store under the per-shard read locks
// and stores the outcome in an immutable record slice. After construction the
// cursor never reads the live cache again, so a concurrent Set, Del, Clear or
// TTL cleanup cannot make the result mix two generations. The snapshot holds no
// cache lock and registers no callback with the cache; ordinary Get/Set/Del
// calls are never blocked by the mere existence of a snapshot.
//
// Traversal is positional: Next advances the cursor only when an entry is
// returned. Stopping because of context cancellation, an explicit Cancel or a
// callback error therefore leaves every already delivered entry intact and
// the first undelivered position untouched. Calling Next again (with a fresh
// context) or ForEach/Drain on the same Snapshot continues at that position
// without replaying or skipping entries.
//
// Close releases the captured records and moves the snapshot to the terminal
// SnapshotClosed state. Close is idempotent. A traversal that stops before the
// last entry is never reported as SnapshotComplete.
//
// A Snapshot is safe for concurrent use of its methods; advancing the cursor
// from multiple goroutines turns it into a competing work queue where each
// manifest position is delivered once. The usual audit pattern is one traversal
// goroutine plus concurrent cache mutation.
type Snapshot[K Key, V any] struct {
	// size is the manifest length and stays valid after Close for Len.
	size int

	mu sync.Mutex
	// records is the captured generation, indexed by manifest position. It is
	// treated as immutable while published and is set to nil by Close so the
	// captured values can be garbage collected.
	records []SnapshotEntry[K, V]
	// pos is the number of manifest positions already delivered.
	pos int
	// state is the lifecycle state; guarded by mu.
	state SnapshotState
	// canceled is the latched explicit-Cancel flag; guarded by mu. Context
	// cancellation is evaluated per Next call and does not latch here.
	canceled bool
}

// NewSnapshot captures a single consistent generation for the ordered keys.
// The returned Snapshot traverses keys in the supplied order, including
// positions whose key is empty-valued, missing or expired; each such position
// is reported through SnapshotEntry.Found rather than dropped.
//
// The caller's key slice itself is not retained; each key value is stored in
// its entry. String keys (the common case) are immutable. For []byte-backed
// key types the entry shares the caller's backing array, so the key bytes must
// not be mutated after NewSnapshot, the same ownership convention as passing
// keys to Cache.Get.
//
// Capture takes the ordinary per-shard read locks for the duration of the
// lookup sweep only; it does not hold any lock while the returned cursor is
// traversed.
func (c *Cache[K, V]) NewSnapshot(keys []K) (*Snapshot[K, V], error) {
	if c == nil {
		return nil, ErrSnapshotNilCache
	}

	s := &Snapshot[K, V]{
		size:  len(keys),
		state: SnapshotActive,
	}
	if len(keys) == 0 {
		s.state = SnapshotComplete
		return s, nil
	}

	// One capture timestamp adjudicates TTL for the whole manifest.
	capturedAt := time.Now()
	s.records = c.captureSnapshotEntries(keys, capturedAt)
	return s, nil
}

// captureSnapshotEntries resolves every key into a record in manifest order.
// Requests are grouped by store shard so each shard's read lock is acquired at
// most once and all lookups for that shard form one read-side critical section.
func (c *Cache[K, V]) captureSnapshotEntries(keys []K, capturedAt time.Time) []SnapshotEntry[K, V] {
	n := len(keys)
	records := make([]SnapshotEntry[K, V], n)

	type keyHash struct {
		hash     uint64
		conflict uint64
	}
	hashes := make([]keyHash, n)
	byShard := make([][]int, numShards)
	for i, key := range keys {
		h, conflict := c.keyToHash(key)
		hashes[i] = keyHash{hash: h, conflict: conflict}
		shard := h % numShards
		byShard[shard] = append(byShard[shard], i)
	}

	sm, _ := c.storedItems.(*shardedMap[V])
	for shardIndex, indices := range byShard {
		if len(indices) == 0 {
			continue
		}

		if sm == nil {
			// Defensive fallback for alternative store implementations. The
			// default store installed by NewCache is always *shardedMap.
			for _, i := range indices {
				h := hashes[i]
				value, ok := c.storedItems.Get(h.hash, h.conflict)
				records[i] = SnapshotEntry[K, V]{Key: keys[i], Value: value, Found: ok}
			}
			continue
		}

		shard := sm.shards[shardIndex]
		shard.RLock()
		for _, i := range indices {
			h := hashes[i]
			entry := SnapshotEntry[K, V]{Key: keys[i]}

			item, ok := shard.data[h.hash]
			// The conflict hash disambiguates hash collisions exactly like
			// lockedMap.get does. A mismatch is a missing key for this manifest
			// position.
			if ok && (h.conflict == 0 || h.conflict == item.conflict) {
				entry.Expiration = item.expiration
				if item.expiration.IsZero() || !capturedAt.After(item.expiration) {
					entry.Value = item.value
					entry.Found = true
				}
				// An expired item keeps Found=false while retaining its
				// Expiration, so TTL is decided by this capture instant.
			}
			records[i] = entry
		}
		shard.RUnlock()
	}

	return records
}

// Next returns the next manifest entry in order.
//
// It returns ErrSnapshotEnd once all entries have been delivered; the final
// entry is returned with a nil error and the state becomes SnapshotComplete.
// If ctx is canceled before the next position is delivered, Next returns the
// context's error and leaves the cursor on that undelivered position; the
// snapshot state becomes SnapshotCanceled and a later Next with a live context
// resumes at the same position. Explicit Cancel latches ErrSnapshotCanceled
// until Resume is called. After Close, Next returns ErrSnapshotClosed.
//
// Next never blocks on cache locks or channels: the snapshot is fully
// captured, so cancellation is observed at entry boundaries only.
func (s *Snapshot[K, V]) Next(ctx context.Context) (SnapshotEntry[K, V], error) {
	if ctx == nil {
		ctx = context.Background()
	}

	s.mu.Lock()
	if s.state == SnapshotClosed {
		s.mu.Unlock()
		return SnapshotEntry[K, V]{}, ErrSnapshotClosed
	}
	// Completion is sticky and takes precedence over a canceled context: if
	// the last entry was already delivered, the result is the complete end.
	if s.pos >= s.size {
		s.state = SnapshotComplete
		s.mu.Unlock()
		return SnapshotEntry[K, V]{}, ErrSnapshotEnd
	}
	if err := ctx.Err(); err != nil {
		s.state = SnapshotCanceled
		s.mu.Unlock()
		return SnapshotEntry[K, V]{}, err
	}
	if s.canceled {
		s.state = SnapshotCanceled
		s.mu.Unlock()
		return SnapshotEntry[K, V]{}, ErrSnapshotCanceled
	}

	entry := s.records[s.pos]
	s.pos++
	if s.pos == s.size {
		s.state = SnapshotComplete
	} else if s.state == SnapshotCanceled {
		// Resuming after a context-driven stop: traversal is live again.
		s.state = SnapshotActive
	}
	s.mu.Unlock()
	return entry, nil
}

// ForEach delivers remaining entries in order to fn. It stops and returns the
// first non-nil error from Next or fn without advancing past the entry that
// was not delivered. A nil return from fn continues the traversal. Reaching the
// end returns nil and leaves the snapshot in SnapshotComplete.
//
// If fn returns an error to stop early, that item has already been delivered
// as a complete entry and the cursor points at the following position; calling
// ForEach or Drain on the same snapshot continues there.
func (s *Snapshot[K, V]) ForEach(ctx context.Context, fn func(SnapshotEntry[K, V]) error) error {
	if fn == nil {
		return errors.New("ristretto: Snapshot.ForEach requires a non-nil callback")
	}
	for {
		entry, err := s.Next(ctx)
		if err != nil {
			if errors.Is(err, ErrSnapshotEnd) {
				return nil
			}
			return err
		}
		if err := fn(entry); err != nil {
			return err
		}
	}
}

// Drain returns all remaining entries in manifest order. It is a convenience
// over ForEach; if ctx is canceled the already collected entries are returned
// together with the context error and the cursor stays resumable.
func (s *Snapshot[K, V]) Drain(ctx context.Context) ([]SnapshotEntry[K, V], error) {
	entries := make([]SnapshotEntry[K, V], 0, s.Remaining())
	err := s.ForEach(ctx, func(entry SnapshotEntry[K, V]) error {
		entries = append(entries, entry)
		return nil
	})
	return entries, err
}

// Cancel requests that the traversal stop at the next entry boundary. It
// latches the cancellation: subsequent Next/ForEach/Drain calls return
// ErrSnapshotCanceled until Resume is called. Cancel is a no-op on a completed
// or closed snapshot.
func (s *Snapshot[K, V]) Cancel() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.state == SnapshotClosed || s.state == SnapshotComplete {
		return
	}
	s.canceled = true
	s.state = SnapshotCanceled
}

// Resume clears a latched Cancel and moves a SnapshotCanceled cursor back to
// SnapshotActive so the same object can continue. It returns ErrSnapshotClosed
// after Close. Resuming a snapshot that was stopped via a canceled context is
// not required: simply call Next/ForEach/Drain with a live context.
func (s *Snapshot[K, V]) Resume() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.state == SnapshotClosed {
		return ErrSnapshotClosed
	}
	s.canceled = false
	if s.state == SnapshotCanceled {
		s.state = SnapshotActive
	}
	return nil
}

// Close releases the captured manifest records and puts the snapshot into the
// terminal SnapshotClosed state. Close is idempotent and safe to call
// concurrently with traversal; after it returns every cursor call fails with
// ErrSnapshotClosed. Close does not touch the backing cache and does not wait
// for any traversal goroutine (Next is non-blocking), so callers that share a
// snapshot across goroutines should synchronize their traversal shutdown as
// usual.
func (s *Snapshot[K, V]) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.state == SnapshotClosed {
		return nil
	}
	s.state = SnapshotClosed
	s.canceled = false
	// Drop the captured generation so values held only by the snapshot can be
	// reclaimed. The size/pos counters are retained for inspection.
	s.records = nil
	return nil
}

// State returns the current deterministic lifecycle state.
func (s *Snapshot[K, V]) State() SnapshotState {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.state
}

// Len returns the total number of manifest positions, including missing,
// empty-valued and expired positions.
func (s *Snapshot[K, V]) Len() int {
	return s.size
}

// Delivered returns the number of positions already handed to a caller. The
// cursor advances only after an entry is successfully returned, so this count
// is exactly the number of complete items retained from the traversal.
func (s *Snapshot[K, V]) Delivered() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.pos
}

// Remaining returns the number of manifest positions not yet delivered.
func (s *Snapshot[K, V]) Remaining() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.size - s.pos
}

// Complete reports whether every manifest entry has been delivered. It is
// false after cancellation, an early callback stop or Close, so early
// termination can never be mistaken for a full result.
func (s *Snapshot[K, V]) Complete() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.state == SnapshotComplete
}
