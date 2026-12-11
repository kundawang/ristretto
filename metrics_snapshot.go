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
	"time"
)

// ErrMetricsSnapshotCanceled wraps the context error of a metrics collection
// that was canceled (or timed out) before a complete snapshot could be
// returned. It can be checked with errors.Is together with context.Canceled
// (or context.DeadlineExceeded). A canceled collection never returns a partial
// MetricsSnapshot and never publishes through a MetricsCollector.
var ErrMetricsSnapshotCanceled = errors.New("ristretto: metrics snapshot collection canceled")

// MetricsSnapshot is an immutable, same-generation point-in-time copy of every
// counter maintained by Metrics.
//
// A MetricsSnapshot is produced by one coordinated collection sweep
// (Metrics.Snapshot or Metrics.CollectSnapshot): all fields are read while the
// snapshot coherence lock excludes the Clear reset, so the vector can never
// combine counters from two different collection instants or two Clear
// generations. In particular the monitoring panel can derive a hit ratio from
// Hits and Misses of the same vector instead of calling Metrics.Hits,
// Metrics.Misses and Metrics.KeysAdded separately, which observe different
// moments and could transiently report an impossible ratio.
//
// The zero value is a valid empty snapshot (all counters zero, Generation 0).
// MetricsSnapshot is a value type: retaining or passing it never shares
// mutable counter state with the cache.
type MetricsSnapshot struct {
	// Generation is the Clear epoch of every counter in this snapshot: 0 for
	// the lifetime before the first Metrics.Clear/Cache.Clear and incremented
	// once per Clear. Because the sweep and the reset are serialized, all
	// fields in the snapshot belong to this exact generation.
	Generation uint64

	// Sequence is the process-wide, monotonically increasing ordinal of this
	// successful collection on the source Metrics (1 for the first
	// collection). It lets a panel order observations without trusting wall
	// clocks.
	Sequence uint64

	// CollectedAt is the instant the sweep ran.
	CollectedAt time.Time

	// Hits is the number of Get calls that found a live value.
	Hits uint64
	// Misses is the number of Get calls that did not find a live value.
	Misses uint64

	// KeysAdded is the number of new keys admitted by the policy and stored
	// (the legacy keyAdd counter, identical to Metrics.KeysAdded).
	KeysAdded uint64
	// KeysUpdated is the number of resident keys overwritten (the legacy
	// keyUpdate counter, identical to Metrics.KeysUpdated).
	KeysUpdated uint64
	// KeysEvicted is the legacy keyEvict total (identical to
	// Metrics.KeysEvicted): every successful sampledLFU removal, which covers
	// policy pressure evictions, TTL expiry cleanup and explicit Cache.Del.
	KeysEvicted uint64
	// KeysDeleted is the number of explicit Cache.Del removals of tracked keys
	// (the finer keyDelete counter). It is a subset of KeysEvicted; the
	// remaining removals are pressure evictions and TTL expiries.
	KeysDeleted uint64

	// CostAdded is the accumulated cost admitted/updated (same encoding as
	// Metrics.CostAdded, including the signed cost-delta adjustment for
	// cheaper overwrites).
	CostAdded uint64
	// CostEvicted is the sum of costs removed through sampledLFU.del (same as
	// Metrics.CostEvicted).
	CostEvicted uint64

	// SetsDropped counts Set calls that never entered the set buffer.
	SetsDropped uint64
	// SetsRejected counts new items refused by the admission policy.
	SetsRejected uint64

	// GetsDropped counts Get frequency batches dropped by the get ring.
	GetsDropped uint64
	// GetsKept counts Get frequency batches accepted by the policy.
	GetsKept uint64
}

// GetsTotal returns Hits + Misses, the total number of Get calls represented
// by the snapshot.
func (s MetricsSnapshot) GetsTotal() uint64 {
	return s.Hits + s.Misses
}

// HitRatio returns Hits / (Hits + Misses) computed from this same-generation
// vector. It returns 0 when there were no accesses, matching Metrics.Ratio.
// Because numerator and denominator come from one snapshot, the result is
// always a well-formed ratio in [0, 1] for the observed generation.
func (s MetricsSnapshot) HitRatio() float64 {
	total := s.Hits + s.Misses
	if total == 0 {
		return 0
	}
	return float64(s.Hits) / float64(total)
}

// RemovedByEviction returns KeysEvicted - KeysDeleted, i.e. removals caused by
// policy pressure or TTL cleanup rather than an explicit Cache.Del.
func (s MetricsSnapshot) RemovedByEviction() uint64 {
	return s.KeysEvicted - s.KeysDeleted
}

// Validate checks the algebraic constraints that every coherent snapshot must
// satisfy. It is intended for collectors and acceptance checks; the core
// collection paths already produce vectors that pass it.
func (s MetricsSnapshot) Validate() error {
	// Unsigned addition can only wrap at MaxUint64; guard the access algebra
	// so a corrupted/hand-built snapshot cannot silently produce a bad ratio.
	if s.Hits > s.Hits+s.Misses {
		return fmt.Errorf("ristretto: access algebra violated: hits %d + misses %d overflow", s.Hits, s.Misses)
	}
	// Every explicit deletion is one of the legacy eviction-counter removals.
	// The paired accounting in defaultPolicy.Del is serialized with snapshot
	// sweeps, so this holds for snapshots produced by Metrics.
	if s.KeysEvicted < s.KeysDeleted {
		return fmt.Errorf("ristretto: deletion algebra violated: keys-evicted %d < keys-deleted %d",
			s.KeysEvicted, s.KeysDeleted)
	}
	if r := s.HitRatio(); r < 0 || r > 1 {
		return fmt.Errorf("ristretto: hit ratio out of range: %v", r)
	}
	return nil
}

// String renders the snapshot as a stable one-line diagnostic, including the
// generation and the same-vector hit ratio.
func (s MetricsSnapshot) String() string {
	return fmt.Sprintf(
		"metrics-snapshot generation=%d sequence=%d hits=%d misses=%d "+
			"keys-added=%d keys-updated=%d keys-evicted=%d keys-deleted=%d "+
			"cost-added=%d cost-evicted=%d sets-dropped=%d sets-rejected=%d "+
			"gets-dropped=%d gets-kept=%d hit-ratio=%.2f",
		s.Generation, s.Sequence, s.Hits, s.Misses,
		s.KeysAdded, s.KeysUpdated, s.KeysEvicted, s.KeysDeleted,
		s.CostAdded, s.CostEvicted, s.SetsDropped, s.SetsRejected,
		s.GetsDropped, s.GetsKept, s.HitRatio(),
	)
}

// Snapshot returns one same-generation copy of all metrics counters.
//
// The call is self-contained: it performs the complete field sweep under the
// coherence read lock and returns an immutable value. Callers never need to
// call the individual Metrics accessors and retry until the numbers look
// consistent; a single Snapshot return is already one collection point.
//
// Snapshot is safe for concurrent use and never blocks on cache channels or
// cache locks other than the short snapshot-coherence RWMutex. A nil *Metrics
// (for example a cache created with Config.Metrics=false) returns the zero
// snapshot.
func (p *Metrics) Snapshot() MetricsSnapshot {
	if p == nil {
		return MetricsSnapshot{}
	}
	p.snapshotMu.RLock()
	defer p.snapshotMu.RUnlock()
	sequence := p.collectSeq.Add(1)
	return p.captureSnapshot(p.epoch, sequence, time.Now())
}

// Generation returns the current Clear epoch of the metrics: 0 before the
// first Clear and incremented by every Metrics.Clear (which Cache.Clear and
// Cache.Close invoke). It is the same Generation label carried by snapshots.
func (p *Metrics) Generation() uint64 {
	if p == nil {
		return 0
	}
	p.snapshotMu.RLock()
	defer p.snapshotMu.RUnlock()
	return p.epoch
}

// CollectSnapshot is the context-aware collection entry point used by panels
// that need cancellation or deadline control.
//
// It runs the same coordinated sweep as Snapshot. If ctx is canceled before
// collection starts, while the coherence lock is held, or at the completion
// boundary, CollectSnapshot returns the zero MetricsSnapshot together with an
// error joining ErrMetricsSnapshotCanceled and ctx.Err(); no partially filled
// snapshot is ever returned. A failed or canceled attempt does not reset or
// otherwise damage the Metrics, and a later call with a live context collects
// normally. On success the returned snapshot has passed Validate.
func (p *Metrics) CollectSnapshot(ctx context.Context) (MetricsSnapshot, error) {
	if p == nil {
		// Metrics disabled: there are no counters to collect.
		return MetricsSnapshot{}, nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return MetricsSnapshot{}, joinSnapshotCancel(err)
	}

	p.snapshotMu.RLock()
	// Re-check cancellation after joining the coherence section: the sweep is
	// a bounded lock-free atomic read, but a cancellation arriving while we
	// wait for the lock must still withhold the result.
	if err := ctx.Err(); err != nil {
		p.snapshotMu.RUnlock()
		return MetricsSnapshot{}, joinSnapshotCancel(err)
	}
	sequence := p.collectSeq.Add(1)
	snap := p.captureSnapshot(p.epoch, sequence, time.Now())
	p.snapshotMu.RUnlock()

	// A cancellation observed after the sweep still discards the value for
	// this attempt: the caller asked for a collection bound to ctx, and the
	// lifecycle contract is that a canceled collection publishes nothing.
	if err := ctx.Err(); err != nil {
		return MetricsSnapshot{}, joinSnapshotCancel(err)
	}
	if err := snap.Validate(); err != nil {
		return MetricsSnapshot{}, err
	}
	return snap, nil
}

// captureSnapshot reads every counter. The caller must hold snapshotMu for
// reading (or otherwise be serialized against Clear's reset).
func (p *Metrics) captureSnapshot(generation, sequence uint64, collectedAt time.Time) MetricsSnapshot {
	return MetricsSnapshot{
		Generation:   generation,
		Sequence:     sequence,
		CollectedAt:  collectedAt,
		Hits:         p.get(hit),
		Misses:       p.get(miss),
		KeysAdded:    p.get(keyAdd),
		KeysUpdated:  p.get(keyUpdate),
		KeysEvicted:  p.get(keyEvict),
		KeysDeleted:  p.get(keyDelete),
		CostAdded:    p.get(costAdd),
		CostEvicted:  p.get(costEvict),
		SetsDropped:  p.get(dropSets),
		SetsRejected: p.get(rejectSets),
		GetsDropped:  p.get(dropGets),
		GetsKept:     p.get(keepGets),
	}
}

// snapshotLock/snapshotUnlock serialize paired delete accounting and Clear's
// reset with snapshot sweeps. They are nil-safe so policy code can use them
// even when metrics are disabled (p.metrics == nil).
func (p *Metrics) snapshotLock() {
	if p != nil {
		p.snapshotMu.Lock()
	}
}

func (p *Metrics) snapshotUnlock() {
	if p != nil {
		p.snapshotMu.Unlock()
	}
}

func joinSnapshotCancel(err error) error {
	// errors.Join keeps both the stable sentinel (for errors.Is against
	// ErrMetricsSnapshotCanceled) and the underlying context error (for
	// errors.Is against context.Canceled / DeadlineExceeded).
	return errors.Join(ErrMetricsSnapshotCanceled, err)
}

// MetricsSnapshotValidator inspects a collected snapshot before publication.
// Returning an error rejects the attempt: the collector publishes nothing and
// keeps the previous good snapshot.
type MetricsSnapshotValidator func(MetricsSnapshot) error

// MetricsCollector is a concurrency-safe publishing collector for a monitoring
// panel. It turns each collection tick into an atomic publish boundary:
//
//   - Collect gathers one self-consistent same-generation MetricsSnapshot and,
//     only when collection and validation both succeed, atomically stores it as
//     the latest published snapshot;
//   - a canceled, timed-out or invalid collection returns an error and does
//     not replace the previous Latest, so the panel never observes a half
//     tuple or a mixed generation;
//   - the collector itself holds no cache lock and does not affect the cache's
//     hot paths; ordinary Metrics single-count methods keep their semantics.
//
// A typical panel loop calls Collect on a ticker and renders Latest; callers
// that only need a one-off coherent vector can use Metrics.Snapshot directly.
type MetricsCollector struct {
	metrics *Metrics

	mu        sync.RWMutex
	latest    MetricsSnapshot
	hasLatest bool
	validate  MetricsSnapshotValidator
}

// NewMetricsCollector creates a publisher backed by m. The default validator
// runs MetricsSnapshot.Validate on every successful sweep. A nil m is allowed:
// collections then yield the zero snapshot.
func NewMetricsCollector(m *Metrics) *MetricsCollector {
	return &MetricsCollector{
		metrics: m,
		validate: func(s MetricsSnapshot) error {
			return s.Validate()
		},
	}
}

// NewMetricsCollectorWithValidator is like NewMetricsCollector but uses
// validate (when non-nil) instead of the built-in algebra check. The validator
// may implement additional report-specific consistency rules; its error rejects
// the whole collection attempt.
func NewMetricsCollectorWithValidator(m *Metrics, validate MetricsSnapshotValidator) *MetricsCollector {
	col := NewMetricsCollector(m)
	if validate != nil {
		col.validate = validate
	}
	return col
}

// Collect runs one collection attempt bound to ctx and publishes the result on
// success. On failure it returns the zero snapshot and the error; the previous
// Latest (if any) is retained unchanged. Collect is safe for concurrent use,
// though a panel normally drives it from one ticker goroutine.
func (col *MetricsCollector) Collect(ctx context.Context) (MetricsSnapshot, error) {
	if col == nil {
		return MetricsSnapshot{}, errors.New("ristretto: nil metrics collector")
	}
	snap, err := col.metrics.CollectSnapshot(ctx)
	if err != nil {
		return MetricsSnapshot{}, err
	}
	if col.validate != nil {
		if err := col.validate(snap); err != nil {
			return MetricsSnapshot{}, err
		}
	}

	col.mu.Lock()
	col.latest = snap
	col.hasLatest = true
	col.mu.Unlock()
	return snap, nil
}

// Latest returns the most recently successfully published snapshot. The bool
// is false before the first successful Collect (or after every attempt failed).
func (col *MetricsCollector) Latest() (MetricsSnapshot, bool) {
	if col == nil {
		return MetricsSnapshot{}, false
	}
	col.mu.RLock()
	defer col.mu.RUnlock()
	return col.latest, col.hasLatest
}

// MetricsSnapshot returns one same-generation snapshot of this cache's
// metrics. It is the cache-level convenience for code that holds a *Cache;
// see Metrics.Snapshot for the semantics. A nil cache or a cache created with
// Config.Metrics=false returns the zero snapshot.
func (c *Cache[K, V]) MetricsSnapshot() MetricsSnapshot {
	if c == nil || c.Metrics == nil {
		return MetricsSnapshot{}
	}
	return c.Metrics.Snapshot()
}

// CollectMetricsSnapshot is the context-aware cache-level collection entry
// point; see Metrics.CollectSnapshot.
func (c *Cache[K, V]) CollectMetricsSnapshot(ctx context.Context) (MetricsSnapshot, error) {
	if c == nil || c.Metrics == nil {
		return MetricsSnapshot{}, nil
	}
	return c.Metrics.CollectSnapshot(ctx)
}
