/*
 * SPDX-FileCopyrightText: © 2017-2025 Istari Digital, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */

package ristretto

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// This file is the independent acceptance suite for the consistent, resumable
// key-list snapshot (snapshot.go). It mirrors the audit scenario from the task:
// two fixed key groups are replaced by a whole new generation while a snapshot
// traversal is in flight; the snapshot must reproduce the pre-replacement
// manifest exactly, including empty values, missing keys and TTL judgments.

const snapshotGateGroupN = 96

func snapshotGateCache(t *testing.T) *Cache[string, string] {
	t.Helper()
	c, err := NewCache(&Config[string, string]{
		NumCounters:        1 << 16,
		MaxCost:            1 << 20,
		BufferItems:        64,
		IgnoreInternalCost: true,
	})
	require.NoError(t, err)
	t.Cleanup(c.Close)
	return c
}

func snapshotG1Key(i int) string { return fmt.Sprintf("snap-g1-%04d", i) }
func snapshotG2Key(i int) string { return fmt.Sprintf("snap-g2-%04d", i) }

// snapshotOracle builds the independent expected manifest by reading the cache
// through the ordinary single-key path (Cache.Get + store expiration), never
// through the snapshot under test.
func snapshotOracle(t *testing.T, c *Cache[string, string], keys []string) []SnapshotEntry[string, string] {
	t.Helper()
	want := make([]SnapshotEntry[string, string], len(keys))
	for i, key := range keys {
		value, ok := c.Get(key)
		hash, _ := c.keyToHash(key)
		want[i] = SnapshotEntry[string, string]{
			Key:        key,
			Value:      value,
			Found:      ok,
			Expiration: c.storedItems.Expiration(hash),
		}
	}
	return want
}

func snapshotIndexOf(keys []string, want string) int {
	for i, k := range keys {
		if k == want {
			return i
		}
	}
	return -1
}

// snapshotSeedGeneration1 populates the two fixed groups plus the fixture keys
// that exercise empty values, missing keys, deletion and TTL. It returns the
// ordered audit manifest.
func snapshotSeedGeneration1(t *testing.T, c *Cache[string, string]) []string {
	t.Helper()
	for i := 0; i < snapshotGateGroupN; i++ {
		v1 := fmt.Sprintf("gen1-g1-%04d", i)
		if i%17 == 0 {
			// Empty string is a real value: Found must stay true.
			v1 = ""
		}
		require.True(t, c.Set(snapshotG1Key(i), v1, 1))

		v2 := fmt.Sprintf("gen1-g2-%04d", i)
		if i%13 == 0 {
			v2 = ""
		}
		require.True(t, c.Set(snapshotG2Key(i), v2, 1))
	}

	require.True(t, c.Set("snap-special-empty", "", 1))
	require.True(t, c.Set("snap-deleted", "gen1-deleted-value", 1))
	c.Del("snap-deleted")
	// A TTL already in the past by the time the snapshot is captured.
	require.True(t, c.SetWithTTL("snap-ttl-dead", "gen1-ttl-dead", 1, time.Nanosecond))
	// A long-lived TTL key.
	require.True(t, c.SetWithTTL("snap-ttl-fresh", "gen1-ttl-fresh", 1, time.Hour))

	// Force every buffered write (including the delete) to be applied before
	// the independent oracle and the snapshot are built.
	c.Wait()

	keys := make([]string, 0, 2*snapshotGateGroupN+6)
	for i := 0; i < snapshotGateGroupN; i++ {
		keys = append(keys, snapshotG1Key(i), snapshotG2Key(i))
		switch i {
		case 10:
			keys = append(keys, "snap-special-empty", "snap-missing-never-1")
		case 40:
			keys = append(keys, "snap-deleted", "snap-ttl-dead")
		case 70:
			keys = append(keys, "snap-ttl-fresh", "snap-missing-never-2")
		}
	}
	return keys
}

// snapshotReplaceGeneration2 overwrites BOTH fixed groups in full with a new
// generation. Every gen1 group key (including the ones whose gen1 value was
// the empty string) becomes a non-empty gen2 marker.
func snapshotReplaceGeneration2(c *Cache[string, string]) {
	for i := 0; i < snapshotGateGroupN; i++ {
		c.Set(snapshotG1Key(i), fmt.Sprintf("gen2-g1-%04d", i), 1)
		c.Set(snapshotG2Key(i), fmt.Sprintf("gen2-g2-%04d", i), 1)
	}
	c.Wait()
}

// TestSnapshotAcceptanceGate is the master acceptance gate. It runs the exact
// scenario from the task statement:
//
//  1. two fixed key groups exist in generation 1 together with empty, missing,
//     deleted and TTL fixture positions;
//  2. an independent manifest (oracle) is recorded through ordinary reads;
//  3. a snapshot is opened over the ordered manifest;
//  4. the traversal is parked mid-list while another coroutine replaces both
//     groups wholesale with generation 2, then is canceled at the half point;
//  5. the same snapshot object is resumed and the complete result is compared
//     position by position with the pre-replacement oracle;
//  6. ordinary single-key reads after the swap see generation 2 immediately;
//  7. Close gives the terminal state and releases the captured records.
func TestSnapshotAcceptanceGate(t *testing.T) {
	c := snapshotGateCache(t)
	keys := snapshotSeedGeneration1(t, c)
	const m = 2*snapshotGateGroupN + 6
	require.Len(t, keys, m)

	// The independent pre-replacement list.
	want := snapshotOracle(t, c, keys)

	// The oracle must actually encode the tricky judgments.
	emptyIdx := snapshotIndexOf(keys, "snap-special-empty")
	require.NotEqual(t, -1, emptyIdx)
	require.True(t, want[emptyIdx].Found, "empty value is still present")
	require.Equal(t, "", want[emptyIdx].Value)

	for _, missing := range []string{"snap-missing-never-1", "snap-missing-never-2"} {
		idx := snapshotIndexOf(keys, missing)
		require.NotEqual(t, -1, idx)
		require.False(t, want[idx].Found, "%s must be missing from the oracle", missing)
	}
	deletedIdx := snapshotIndexOf(keys, "snap-deleted")
	require.False(t, want[deletedIdx].Found, "deleted key must be missing")
	deadTTLIdx := snapshotIndexOf(keys, "snap-ttl-dead")
	require.False(t, want[deadTTLIdx].Found, "expired TTL key must be missing")
	require.False(t, want[deadTTLIdx].Expiration.IsZero(), "captured expiration retained for TTL adjudication")
	freshTTLIdx := snapshotIndexOf(keys, "snap-ttl-fresh")
	require.True(t, want[freshTTLIdx].Found)
	require.False(t, want[freshTTLIdx].Expiration.IsZero())

	snap, err := c.NewSnapshot(keys)
	require.NoError(t, err)
	require.Equal(t, m, snap.Len())
	require.Equal(t, SnapshotActive, snap.State())

	const barrierAt = m / 4 // park the traversal here while the swap lands
	const cancelAt = m / 2  // cancel after this many complete items

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var prefixMu sync.Mutex
	prefix := make([]SnapshotEntry[string, string], 0, cancelAt)
	swapHalf := make(chan struct{})
	swapDone := make(chan struct{})

	traversalErr := make(chan error, 1)
	go func() {
		err := snap.ForEach(ctx, func(entry SnapshotEntry[string, string]) error {
			prefixMu.Lock()
			prefix = append(prefix, entry)
			n := len(prefix)
			prefixMu.Unlock()

			if n == barrierAt {
				// Hold the traversal at a complete boundary while the other
				// coroutine performs the whole-generation replacement. Waiting
				// on swapHalf guarantees the mutation is already in flight.
				select {
				case <-swapHalf:
				case <-time.After(15 * time.Second):
					t.Errorf("generation swap did not reach its half-way point")
				}
			}
			if n == cancelAt {
				cancel()
			}
			return nil
		})
		traversalErr <- err
	}()

	swapErr := make(chan struct{})
	go func() {
		defer close(swapErr)
		for i := 0; i < snapshotGateGroupN; i++ {
			c.Set(snapshotG1Key(i), fmt.Sprintf("gen2-g1-%04d", i), 1)
			c.Set(snapshotG2Key(i), fmt.Sprintf("gen2-g2-%04d", i), 1)
			if i == snapshotGateGroupN/2 {
				close(swapHalf)
			}
		}
		c.Wait()
		close(swapDone)
	}()

	select {
	case err := <-traversalErr:
		require.ErrorIs(t, err, context.Canceled, "mid-traversal cancel must surface context.Canceled")
	case <-time.After(20 * time.Second):
		t.Fatal("snapshot traversal did not stop after cancellation")
	}
	select {
	case <-swapErr:
	case <-time.After(20 * time.Second):
		t.Fatal("generation replacement did not finish")
	}
	// swapDone is closed after Wait; the barrier may already have passed, but
	// this keeps the phase ordering explicit.
	select {
	case <-swapDone:
	case <-time.After(5 * time.Second):
		t.Fatal("swap completion signal missing")
	}

	// After cancellation only complete items are retained and the cursor is at
	// the first undelivered position.
	prefixMu.Lock()
	gotPrefix := append([]SnapshotEntry[string, string](nil), prefix...)
	prefixMu.Unlock()
	require.Len(t, gotPrefix, cancelAt)
	require.Equal(t, want[:cancelAt], gotPrefix,
		"delivered prefix must be the pre-replacement generation, including items read while the swap ran")
	require.Equal(t, SnapshotCanceled, snap.State())
	require.False(t, snap.Complete(), "a canceled traversal is not a complete result")
	require.Equal(t, cancelAt, snap.Delivered())
	require.Equal(t, m-cancelAt, snap.Remaining())

	// Ordinary single-key reads must immediately observe the committed new
	// generation and must not have been blocked by the open snapshot.
	for i := 0; i < snapshotGateGroupN; i++ {
		v1, ok := c.Get(snapshotG1Key(i))
		require.True(t, ok)
		require.Equal(t, fmt.Sprintf("gen2-g1-%04d", i), v1)
		v2, ok := c.Get(snapshotG2Key(i))
		require.True(t, ok)
		require.Equal(t, fmt.Sprintf("gen2-g2-%04d", i), v2)
	}

	// A fresh snapshot after the swap must independently see generation 2,
	// proving ordinary reads/writes did not regress and the cache is on a
	// single new generation.
	wantGen2 := snapshotOracle(t, c, keys)
	gen2Snap, err := c.NewSnapshot(keys)
	require.NoError(t, err)
	gen2All, err := gen2Snap.Drain(context.Background())
	require.NoError(t, err)
	require.Equal(t, wantGen2, gen2All)
	require.NoError(t, gen2Snap.Close())

	// Resume the SAME canceled object with a live context: no replay, no gap.
	rest, err := snap.Drain(context.Background())
	require.NoError(t, err, "resuming the same snapshot must complete")
	require.Len(t, rest, m-cancelAt)
	require.Equal(t, want[cancelAt:], rest, "resumed suffix must continue the pre-swap manifest exactly")

	full := append(gotPrefix, rest...)
	require.Len(t, full, m)
	require.Equal(t, want, full, "full snapshot must equal the independent pre-replacement list")
	require.Equal(t, SnapshotComplete, snap.State())
	require.True(t, snap.Complete())
	require.Equal(t, m, snap.Delivered())
	require.Equal(t, 0, snap.Remaining())

	// No gen2 marker may have leaked into the snapshot generation.
	for _, entry := range full {
		if entry.Found {
			require.NotContains(t, entry.Value, "gen2-", "snapshot mixed the replacement generation")
		}
	}

	// A completed cursor does not replay.
	_, err = snap.Next(context.Background())
	require.ErrorIs(t, err, ErrSnapshotEnd)
	again, err := snap.Drain(context.Background())
	require.NoError(t, err)
	require.Empty(t, again)

	// Close releases resources and fixes the terminal state.
	require.NoError(t, snap.Close())
	require.NoError(t, snap.Close(), "Close must be idempotent")
	require.Equal(t, SnapshotClosed, snap.State())
	require.False(t, snap.Complete())
	require.Nil(t, snap.records, "Close must release the captured records")
	_, err = snap.Next(context.Background())
	require.ErrorIs(t, err, ErrSnapshotClosed)
	_, err = snap.Drain(context.Background())
	require.ErrorIs(t, err, ErrSnapshotClosed)
}

// TestSnapshotResumeBoundaries exhaustively checks cancellation at every
// meaningful partition point: the delivered prefix and the resumed suffix
// must partition the oracle exactly with no duplicate or skipped position.
func TestSnapshotResumeBoundaries(t *testing.T) {
	c := snapshotGateCache(t)
	const n = 32
	keys := make([]string, n)
	for i := range keys {
		keys[i] = fmt.Sprintf("bound-%02d", i)
		require.True(t, c.Set(keys[i], fmt.Sprintf("value-%02d", i), 1))
	}
	c.Wait()
	want := snapshotOracle(t, c, keys)

	cuts := []int{0, 1, 2, 7, 16, 31, n}
	for _, cut := range cuts {
		t.Run(fmt.Sprintf("cut=%d", cut), func(t *testing.T) {
			snap, err := c.NewSnapshot(keys)
			require.NoError(t, err)

			var first []SnapshotEntry[string, string]
			if cut == 0 {
				ctx, cancel := context.WithCancel(context.Background())
				cancel()
				_, err := snap.Next(ctx)
				require.ErrorIs(t, err, context.Canceled)
			} else {
				ctx, cancel := context.WithCancel(context.Background())
				err = snap.ForEach(ctx, func(entry SnapshotEntry[string, string]) error {
					first = append(first, entry)
					if len(first) == cut {
						cancel()
					}
					return nil
				})
				if cut < n {
					require.ErrorIs(t, err, context.Canceled)
				} else {
					// Cancellation after the final item cannot undo completion.
					require.NoError(t, err)
				}
			}

			require.Equal(t, cut, snap.Delivered())
			if cut < n {
				require.Equal(t, SnapshotCanceled, snap.State())
				require.False(t, snap.Complete())
			} else {
				require.Equal(t, SnapshotComplete, snap.State())
				require.True(t, snap.Complete())
			}

			rest, err := snap.Drain(context.Background())
			require.NoError(t, err)
			got := append(first, rest...)
			require.Equal(t, want, got)
			require.Equal(t, n, snap.Delivered())
			require.Equal(t, SnapshotComplete, snap.State())
			require.NoError(t, snap.Close())
		})
	}
}

// TestSnapshotLifecycleStates verifies the explicit state machine, the
// Close release contract and the nil-cache guard.
func TestSnapshotLifecycleStates(t *testing.T) {
	c := snapshotGateCache(t)
	keys := []string{"life-0", "life-1", "life-2", "life-3", "life-4"}
	for i, key := range keys {
		require.True(t, c.Set(key, fmt.Sprintf("life-value-%d", i), 1))
	}
	c.Wait()
	want := snapshotOracle(t, c, keys)
	bg := context.Background()

	t.Run("empty manifest is complete", func(t *testing.T) {
		snap, err := c.NewSnapshot(nil)
		require.NoError(t, err)
		require.Equal(t, 0, snap.Len())
		require.Equal(t, SnapshotComplete, snap.State())
		_, err = snap.Next(bg)
		require.ErrorIs(t, err, ErrSnapshotEnd)
		require.NoError(t, snap.Close())
		require.Equal(t, SnapshotClosed, snap.State())
		_, err = snap.Next(bg)
		require.ErrorIs(t, err, ErrSnapshotClosed)
		require.NoError(t, snap.Close())
	})

	t.Run("explicit Cancel and Resume on same object", func(t *testing.T) {
		snap, err := c.NewSnapshot(keys)
		require.NoError(t, err)

		first, err := snap.Next(bg)
		require.NoError(t, err)
		require.Equal(t, want[0], first)

		snap.Cancel()
		snap.Cancel() // idempotent latch
		require.Equal(t, SnapshotCanceled, snap.State())
		_, err = snap.Next(bg)
		require.ErrorIs(t, err, ErrSnapshotCanceled)
		require.Equal(t, 1, snap.Delivered())
		require.False(t, snap.Complete())

		require.NoError(t, snap.Resume())
		require.Equal(t, SnapshotActive, snap.State())
		rest, err := snap.Drain(bg)
		require.NoError(t, err)
		require.Equal(t, want[1:], rest)
		require.Equal(t, SnapshotComplete, snap.State())
		require.NoError(t, snap.Resume()) // complete snapshot resume is harmless
		require.NoError(t, snap.Close())
	})

	t.Run("callback early stop keeps complete prefix and resumes", func(t *testing.T) {
		snap, err := c.NewSnapshot(keys)
		require.NoError(t, err)

		stop := errors.New("caller requested early stop")
		var got []SnapshotEntry[string, string]
		err = snap.ForEach(bg, func(entry SnapshotEntry[string, string]) error {
			got = append(got, entry)
			if len(got) == 2 {
				return stop
			}
			return nil
		})
		require.ErrorIs(t, err, stop)
		require.Equal(t, 2, snap.Delivered())
		require.False(t, snap.Complete())
		require.Equal(t, SnapshotActive, snap.State())

		rest, err := snap.Drain(bg)
		require.NoError(t, err)
		require.Equal(t, want[2:], rest)
		require.Equal(t, want, append(got, rest...))
		require.NoError(t, snap.Close())
	})

	t.Run("cancel then close is terminal and releases records", func(t *testing.T) {
		snap, err := c.NewSnapshot(keys)
		require.NoError(t, err)
		ctx, cancel := context.WithCancel(bg)
		cancel()
		_, err = snap.Next(ctx)
		require.ErrorIs(t, err, context.Canceled)

		require.NoError(t, snap.Close())
		require.Equal(t, SnapshotClosed, snap.State())
		require.False(t, snap.Complete())
		require.Nil(t, snap.records)
		_, err = snap.Next(bg)
		require.ErrorIs(t, err, ErrSnapshotClosed)
		require.ErrorIs(t, snap.Resume(), ErrSnapshotClosed)
	})

	t.Run("early close without completion is not complete", func(t *testing.T) {
		snap, err := c.NewSnapshot(keys)
		require.NoError(t, err)
		_, err = snap.Next(bg)
		require.NoError(t, err)
		_, err = snap.Next(bg)
		require.NoError(t, err)

		require.NoError(t, snap.Close())
		require.Equal(t, SnapshotClosed, snap.State())
		require.False(t, snap.Complete())
		require.Equal(t, 2, snap.Delivered())
		require.Nil(t, snap.records)
	})

	t.Run("nil cache", func(t *testing.T) {
		var nilCache *Cache[string, string]
		snap, err := nilCache.NewSnapshot([]string{"anything"})
		require.Nil(t, snap)
		require.ErrorIs(t, err, ErrSnapshotNilCache)
	})
}

// TestSnapshotTTLAdjudication proves TTL outcomes are fixed by the capture
// instant/manifest: a key alive at capture is returned as found even after
// its TTL elapses in the live cache, while an already-expired key is missing at
// capture.
func TestSnapshotTTLAdjudication(t *testing.T) {
	c := snapshotGateCache(t)
	require.True(t, c.SetWithTTL("ttl-short", "captured-alive", 1, 500*time.Millisecond))
	require.True(t, c.SetWithTTL("ttl-dead", "captured-dead", 1, time.Nanosecond))
	require.True(t, c.Set("ttl-forever", "forever-value", 1))
	c.Wait()

	keys := []string{"ttl-short", "ttl-dead", "ttl-forever"}
	snap, err := c.NewSnapshot(keys)
	require.NoError(t, err)

	short, err := snap.Next(context.Background())
	require.NoError(t, err)
	require.Equal(t, "ttl-short", short.Key)
	require.True(t, short.Found)
	require.Equal(t, "captured-alive", short.Value)
	require.False(t, short.Expiration.IsZero())

	// Let the short TTL expire in the live cache.
	time.Sleep(700 * time.Millisecond)
	live, ok := c.Get("ttl-short")
	require.False(t, ok, "ordinary Get must honor the elapsed TTL")
	require.Equal(t, "", live)
	require.True(t, time.Now().After(short.Expiration), "test TTL has elapsed")

	dead, err := snap.Next(context.Background())
	require.NoError(t, err)
	require.Equal(t, "ttl-dead", dead.Key)
	require.False(t, dead.Found, "already-expired TTL key is judged missing at capture")
	require.False(t, dead.Expiration.IsZero())

	forever, err := snap.Next(context.Background())
	require.NoError(t, err)
	require.Equal(t, "ttl-forever", forever.Key)
	require.True(t, forever.Found)
	require.Equal(t, "forever-value", forever.Value)
	require.True(t, forever.Expiration.IsZero())

	_, err = snap.Next(context.Background())
	require.ErrorIs(t, err, ErrSnapshotEnd)
	require.NoError(t, snap.Close())
}

// TestSnapshotDoesNotBlockOrdinaryReads verifies that an open, partially
// consumed snapshot holds no cache lock and does not slow ordinary reads,
// writes or Wait past a generous deadline.
func TestSnapshotDoesNotBlockOrdinaryReads(t *testing.T) {
	c := snapshotGateCache(t)
	const n = 256
	keys := make([]string, n)
	for i := range keys {
		keys[i] = fmt.Sprintf("block-%03d", i)
		require.True(t, c.Set(keys[i], fmt.Sprintf("captured-v-%03d", i), 1))
	}
	c.Wait()

	snap, err := c.NewSnapshot(keys)
	require.NoError(t, err)
	defer func() { _ = snap.Close() }()

	first, err := snap.Next(context.Background())
	require.NoError(t, err)
	require.Equal(t, "block-000", first.Key)

	done := make(chan struct{})
	go func() {
		defer close(done)
		for i := 0; i < 2000; i++ {
			_, _ = c.Get(keys[i%n])
		}
		for i := 0; i < 200; i++ {
			c.Set(keys[i%n], fmt.Sprintf("live-new-%03d", i), 1)
		}
		c.Wait()
	}()

	select {
	case <-done:
	case <-time.After(10 * time.Second):
		t.Fatal("ordinary cache operations were blocked while a snapshot was open")
	}

	// The snapshot still walks its captured generation.
	rest, err := snap.Drain(context.Background())
	require.NoError(t, err)
	require.Len(t, rest, n-1)
	require.Equal(t, "block-001", rest[0].Key)
	require.Equal(t, "captured-v-001", rest[0].Value)
	require.Equal(t, SnapshotComplete, snap.State())
}

// TestSnapshotConcurrentRaceAndLifecycle hammers snapshots, cancellations,
// resumes and closes together with concurrent cache reads/writes/deletes. It is
// designed to be run under `go test -race` and asserts absence of data races
// and lifecycle corruption rather than a single deterministic oracle.
func TestSnapshotConcurrentRaceAndLifecycle(t *testing.T) {
	c := snapshotGateCache(t)
	const n = 64
	keys := make([]string, n)
	for i := range keys {
		keys[i] = fmt.Sprintf("race-%03d", i)
		require.True(t, c.Set(keys[i], fmt.Sprintf("gen0-%03d", i), 1))
	}
	c.Wait()

	var wg sync.WaitGroup

	for w := 0; w < 4; w++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for j := 0; j < 200; j++ {
				key := keys[j%n]
				c.Set(key, fmt.Sprintf("writer-%d-j-%d", id, j), 1)
				if j%7 == 0 {
					c.Del(key)
				}
				if j%11 == 0 {
					c.Set(key, fmt.Sprintf("writer-restore-%d", j), 1)
				}
			}
		}(w)
	}

	for r := 0; r < 4; r++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 300; j++ {
				_, _ = c.Get(keys[j%n])
				_, _ = c.GetTTL(keys[j%n])
			}
		}()
	}

	for s := 0; s < 6; s++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for j := 0; j < 40; j++ {
				snap, err := c.NewSnapshot(keys)
				if err != nil {
					t.Errorf("NewSnapshot: %v", err)
					return
				}

				ctx, cancel := context.WithCancel(context.Background())
				threshold := (j % n) + 1
				delivered := 0
				err = snap.ForEach(ctx, func(entry SnapshotEntry[string, string]) error {
					delivered++
					if delivered == threshold && j%3 == 0 {
						cancel()
					}
					return nil
				})
				if errors.Is(err, context.Canceled) {
					if j%2 == 0 {
						if rerr := snap.Resume(); rerr != nil {
							t.Errorf("Resume: %v", rerr)
						}
					}
					rest, derr := snap.Drain(context.Background())
					if derr != nil {
						t.Errorf("Drain after cancel: %v", derr)
					} else if snap.Delivered() != n && snap.State() != SnapshotClosed {
						t.Errorf("snapshot %d/%d delivered %d, state %s", id, j, snap.Delivered(), snap.State())
					}
					_ = rest
				} else if err != nil {
					t.Errorf("ForEach: %v", err)
				}

				if cerr := snap.Close(); cerr != nil {
					t.Errorf("Close: %v", cerr)
				}
				if cerr := snap.Close(); cerr != nil {
					t.Errorf("duplicate Close: %v", cerr)
				}
			}
		}(s)
	}

	wg.Wait()
	c.Wait()
}
