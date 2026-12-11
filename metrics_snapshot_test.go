/*
 * SPDX-FileCopyrightText: © 2017-2025 Istari Digital, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */

package ristretto

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// This file is the acceptance gate for same-generation metrics snapshots.
//
// The scenario is the one from the task statement: a FIXED sequence
// interleaving hits, misses, overwrites, pressure evictions and clears. An
// independent event list (metricsEventLedger) is built only from observations
// outside Metrics itself -- the boolean returned by Cache.Get, a metric-free
// GetTTL residency probe, the fixed script's operation intent and the OnEvict
// callback stream. At every checkpoint the test takes exactly ONE
// Metrics.Snapshot (never retries or re-reads to patch a mismatch) and checks
// that the whole vector:
//
//   - equals the independent event-list replay for that Clear generation;
//   - satisfies the added/updated/deleted/evicted/hit algebra and the live
//     policy population identity;
//   - agrees with the legacy single-count accessors (compatibility gate);
//   - is self-consistent on every call.
//
// A second group of tests covers canceled/failed collection atomicity and a
// concurrent Clear/collector stress under the race detector.

// gateEventKind is the taxonomy of the independent event list.
type gateEventKind int

const (
	gateHit gateEventKind = iota
	gateMiss
	gateAdd
	gateUpdate
	gateEvict // policy pressure / TTL removal observed through OnEvict
	gateDelete
)

type gateEvent struct {
	kind gateEventKind
	gen  uint64
	key  uint64
}

// metricsEventLedger is the independent, mutex-protected event list. It never
// reads Metrics: its totals are a pure replay of observed script events and
// callbacks.
type metricsEventLedger struct {
	mu     sync.Mutex
	events []gateEvent

	// curGen tags events observed by background callbacks. The test driver
	// advances it at each Clear boundary.
	curGen atomic.Uint64
	// clearing is set around Cache.Clear so the OnEvict callbacks emitted by
	// the Clear reclamation are counted separately from pressure evictions.
	clearing atomic.Bool

	// clearReclaims counts OnEvict callbacks produced inside Cache.Clear.
	clearReclaims atomic.Uint64
	// rejects counts OnReject callbacks (must stay zero in the deterministic
	// sequence because the config makes every new key admissible).
	rejects atomic.Uint64
}

func newMetricsEventLedger() *metricsEventLedger {
	return &metricsEventLedger{}
}

func (l *metricsEventLedger) record(kind gateEventKind, key uint64) {
	l.mu.Lock()
	l.events = append(l.events, gateEvent{kind: kind, gen: l.curGen.Load(), key: key})
	l.mu.Unlock()
}

// onEvict is the Config.OnEvict observer. Pressure-victim callbacks arrive on
// the processItems goroutine; Clear's own reclamation arrives synchronously on
// the Clear caller goroutine while clearing is latched.
func (l *metricsEventLedger) onEvict(item *Item[int]) {
	if l.clearing.Load() {
		l.clearReclaims.Add(1)
		return
	}
	l.record(gateEvict, item.Key)
}

func (l *metricsEventLedger) onReject(_ *Item[int]) {
	l.rejects.Add(1)
}

// get performs a Cache.Get and records the independently observed hit/miss.
func (l *metricsEventLedger) get(c *Cache[int, int], key int) bool {
	_, ok := c.Get(key)
	if ok {
		l.record(gateHit, uint64(key))
	} else {
		l.record(gateMiss, uint64(key))
	}
	return ok
}

// replay returns the cumulative event totals for one Clear generation. The
// mapping to a MetricsSnapshot is:
//
//	Hits          <- gateHit
//	Misses        <- gateMiss
//	KeysAdded     <- gateAdd
//	KeysUpdated   <- gateUpdate
//	KeysDeleted   <- gateDelete
//	KeysEvicted   <- gateEvict + gateDelete (legacy keyEvict counts both)
func (l *metricsEventLedger) replay(gen uint64) (hits, misses, adds, updates, evicts, deletes uint64) {
	l.mu.Lock()
	events := make([]gateEvent, len(l.events))
	copy(events, l.events)
	l.mu.Unlock()
	for _, ev := range events {
		if ev.gen != gen {
			continue
		}
		switch ev.kind {
		case gateHit:
			hits++
		case gateMiss:
			misses++
		case gateAdd:
			adds++
		case gateUpdate:
			updates++
		case gateEvict:
			evicts++
		case gateDelete:
			deletes++
		}
	}
	return
}

func (l *metricsEventLedger) eventCount() int {
	l.mu.Lock()
	defer l.mu.Unlock()
	return len(l.events)
}

// newMetricsGateCache builds the deterministic gate cache:
//   - MaxCost 8 with unit costs and IgnoreInternalCost so the budget arithmetic
//     is exact (each admitted key costs exactly 1);
//   - BufferItems 4096 keeps the Get frequency ring below its drain threshold
//     for the whole fixed sequence, so TinyLFU estimates stay zero and every
//     overflow evicts exactly one victim instead of risking admission rejects;
//   - Metrics enabled with the independent callback ledger wired in.
func newMetricsGateCache(t *testing.T, led *metricsEventLedger) *Cache[int, int] {
	t.Helper()
	cfg := &Config[int, int]{
		NumCounters:        4096,
		MaxCost:            8,
		BufferItems:        4096,
		IgnoreInternalCost: true,
		Metrics:            true,
	}
	if led != nil {
		cfg.OnEvict = led.onEvict
		cfg.OnReject = led.onReject
	}
	c, err := NewCache(cfg)
	require.NoError(t, err)
	t.Cleanup(c.Close)
	return c
}

// assertGateSnapshot takes the single collection under test and reconciles it
// with the independent event list and every algebraic/ compatibility invariant.
func assertGateSnapshot(t *testing.T, c *Cache[int, int], led *metricsEventLedger, gen uint64, where string) MetricsSnapshot {
	t.Helper()

	// Exactly one collection call per checkpoint. The test never loops on
	// separate single-counter reads or retries until values agree.
	snap := c.Metrics.Snapshot()

	hits, misses, adds, updates, evicts, deletes := led.replay(gen)

	require.Equalf(t, gen, snap.Generation, "%s: snapshot generation", where)
	require.Equalf(t, hits, snap.Hits, "%s: hits vs event list", where)
	require.Equalf(t, misses, snap.Misses, "%s: misses vs event list", where)
	require.Equalf(t, adds, snap.KeysAdded, "%s: added vs event list", where)
	require.Equalf(t, updates, snap.KeysUpdated, "%s: updated vs event list", where)
	require.Equalf(t, evicts+deletes, snap.KeysEvicted, "%s: legacy evicted = pressure evicts + explicit deletes", where)
	require.Equalf(t, deletes, snap.KeysDeleted, "%s: deleted vs event list", where)
	// Every scripted key has unit cost and equal-cost overwrites move no
	// cost, so cost totals are the same event counts.
	require.Equalf(t, adds, snap.CostAdded, "%s: cost added", where)
	require.Equalf(t, evicts+deletes, snap.CostEvicted, "%s: cost evicted", where)
	require.Zerof(t, snap.SetsDropped, "%s: sets dropped", where)
	require.Zerof(t, snap.SetsRejected, "%s: sets rejected", where)
	require.Zerof(t, snap.GetsDropped, "%s: gets dropped", where)
	require.Zerof(t, snap.GetsKept, "%s: gets kept", where)

	// The snapshot's own algebra must hold for every returned vector.
	require.NoErrorf(t, snap.Validate(), "%s: snapshot Validate", where)
	totalAccess := hits + misses
	if totalAccess > 0 {
		wantRatio := float64(hits) / float64(totalAccess)
		require.InDeltaf(t, wantRatio, snap.HitRatio(), 1e-12, "%s: same-generation hit ratio", where)
		require.GreaterOrEqual(t, snap.HitRatio(), 0.0)
		require.LessOrEqual(t, snap.HitRatio(), 1.0)
	} else {
		require.Equal(t, 0.0, snap.HitRatio(), "%s: empty ratio", where)
	}

	// Compatibility gate: the existing single-count pointers/methods keep
	// their semantics and report exactly the snapshot fields at this quiescent
	// checkpoint.
	require.Equalf(t, snap.Hits, c.Metrics.Hits(), "%s: Metrics.Hits regression", where)
	require.Equalf(t, snap.Misses, c.Metrics.Misses(), "%s: Metrics.Misses regression", where)
	require.Equalf(t, snap.KeysAdded, c.Metrics.KeysAdded(), "%s: KeysAdded regression", where)
	require.Equalf(t, snap.KeysUpdated, c.Metrics.KeysUpdated(), "%s: KeysUpdated regression", where)
	require.Equalf(t, snap.KeysEvicted, c.Metrics.KeysEvicted(), "%s: KeysEvicted regression", where)
	require.Equalf(t, snap.CostAdded, c.Metrics.CostAdded(), "%s: CostAdded regression", where)
	require.Equalf(t, snap.CostEvicted, c.Metrics.CostEvicted(), "%s: CostEvicted regression", where)
	require.Equalf(t, snap.SetsDropped, c.Metrics.SetsDropped(), "%s: SetsDropped regression", where)
	require.Equalf(t, snap.SetsRejected, c.Metrics.SetsRejected(), "%s: SetsRejected regression", where)
	require.Equalf(t, snap.GetsDropped, c.Metrics.GetsDropped(), "%s: GetsDropped regression", where)
	require.Equalf(t, snap.GetsKept, c.Metrics.GetsKept(), "%s: GetsKept regression", where)
	require.Equalf(t, c.Metrics.Ratio(), snap.HitRatio(), "%s: Ratio regression", where)

	// Key-population algebra against the live policy metadata of the same
	// generation: added keys minus every removal equals the resident key-cost
	// map size. Updates do not change the population; Clear is a generation
	// boundary checked separately.
	c.cachePolicy.Lock()
	resident := uint64(len(c.cachePolicy.evict.keyCosts))
	c.cachePolicy.Unlock()
	require.Equalf(t, resident, snap.KeysAdded-snap.KeysEvicted,
		"%s: population algebra added-removed == resident", where)

	// The deterministic sequence never exercises policy rejection.
	require.Equalf(t, uint64(0), led.rejects.Load(), "%s: unexpected policy rejection", where)

	return snap
}

// assertZeroSnapshotAfterClear verifies the generation boundary: the snapshot
// carries the new epoch and every counter is reset.
func assertZeroSnapshotAfterClear(t *testing.T, c *Cache[int, int], expectedGen uint64, where string) {
	t.Helper()
	snap := c.Metrics.Snapshot()
	require.Equalf(t, expectedGen, snap.Generation, "%s: epoch after Clear", where)
	require.Zerof(t, snap.Hits, "%s: hits reset", where)
	require.Zerof(t, snap.Misses, "%s: misses reset", where)
	require.Zerof(t, snap.KeysAdded, "%s: added reset", where)
	require.Zerof(t, snap.KeysUpdated, "%s: updated reset", where)
	require.Zerof(t, snap.KeysEvicted, "%s: evicted reset", where)
	require.Zerof(t, snap.KeysDeleted, "%s: deleted reset", where)
	require.Zerof(t, snap.CostAdded, "%s: cost added reset", where)
	require.Zerof(t, snap.CostEvicted, "%s: cost evicted reset", where)
	require.Zerof(t, snap.SetsDropped, "%s: drops reset", where)
	require.Zerof(t, snap.SetsRejected, "%s: rejects reset", where)
	require.Zerof(t, snap.GetsDropped, "%s: get drops reset", where)
	require.Zerof(t, snap.GetsKept, "%s: get keeps reset", where)
	require.NoErrorf(t, snap.Validate(), "%s: validate after clear", where)

	c.cachePolicy.Lock()
	resident := len(c.cachePolicy.evict.keyCosts)
	c.cachePolicy.Unlock()
	require.Zerof(t, resident, "%s: policy map cleared", where)
}

// runFixedMetricsSequence executes the fixed interleaved script for one Clear
// generation and reconciles a snapshot after every beat. The operation order
// and keys are hard-coded; only the observed hit/miss outcomes of reads that
// may target a randomly sampled victim are taken from the Get boolean and
// recorded independently.
func runFixedMetricsSequence(t *testing.T, c *Cache[int, int], led *metricsEventLedger, gen uint64) {
	t.Helper()
	led.curGen.Store(gen)
	value := func(k int) int { return int(gen)*1000 + k }

	// Beat 1: six new keys inside the 8-unit budget.
	for k := 1; k <= 6; k++ {
		require.Truef(t, c.Set(k, value(k), 1), "gen %d seed set key %d", gen, k)
		led.record(gateAdd, uint64(k))
	}
	c.Wait()
	assertGateSnapshot(t, c, led, gen, fmt.Sprintf("gen%d beat1-seed", gen))

	// Beat 2: fixed interleaving of hits and misses. The missing keys are
	// unique per generation so reuse across Clear cannot mask a boundary bug.
	require.Truef(t, led.get(c, 1), "gen %d get(1) expected hit", gen)
	require.Truef(t, led.get(c, 2), "gen %d get(2) expected hit", gen)
	missA := 100 + int(gen)*7
	missB := 101 + int(gen)*7
	require.Falsef(t, led.get(c, missA), "gen %d get(%d) expected miss", gen, missA)
	require.Truef(t, led.get(c, 1), "gen %d get(1) second hit", gen)
	require.Falsef(t, led.get(c, missB), "gen %d get(%d) expected miss", gen, missB)
	// The hit values must be the ones written in this generation.
	if v, ok := c.Get(1); ok {
		// This extra Get is itself a hit; account for it through the ledger so
		// the next checkpoint still reconciles.
		led.record(gateHit, 1)
		require.Equal(t, value(1), v)
	} else {
		t.Fatalf("gen %d key 1 vanished before overwrite", gen)
	}
	c.Wait()
	assertGateSnapshot(t, c, led, gen, fmt.Sprintf("gen%d beat2-reads", gen))

	// Beat 3: overwrite key 1 with a new value at the same unit cost.
	_, present := c.GetTTL(1)
	require.Truef(t, present, "gen %d key 1 resident before overwrite", gen)
	require.Truef(t, c.Set(1, 9000+int(gen), 1), "gen %d overwrite set", gen)
	c.Wait()
	h, conflict := c.keyToHash(1)
	got, ok := c.storedItems.Get(h, conflict)
	require.Truef(t, ok, "gen %d overwritten key stored", gen)
	require.Equalf(t, 9000+int(gen), got, "gen %d overwrite value", gen)
	led.record(gateUpdate, 1)
	assertGateSnapshot(t, c, led, gen, fmt.Sprintf("gen%d beat3-overwrite", gen))

	// Beat 4: fill the remaining budget with keys 7 and 8, then three overflow
	// adds. With all frequency estimates zero each overflow removes exactly
	// one victim (counts are deterministic even though victim identity is not).
	for _, k := range []int{7, 8} {
		require.Truef(t, c.Set(k, value(k), 1), "gen %d fill key %d", gen, k)
		led.record(gateAdd, uint64(k))
	}
	c.Wait()
	assertGateSnapshot(t, c, led, gen, fmt.Sprintf("gen%d beat4-fill", gen))

	for _, k := range []int{9, 10, 11} {
		require.Truef(t, c.Set(k, value(k), 1), "gen %d overflow key %d", gen, k)
		led.record(gateAdd, uint64(k))
		// Wait makes the policy Add, the victim removal, the OnEvict callback
		// and every metric increment for this beat visible.
		c.Wait()
		assertGateSnapshot(t, c, led, gen, fmt.Sprintf("gen%d beat4-overflow-key%d", gen, k))
	}

	// Interleave reads across the evicted population; outcomes are recorded
	// from the real Get result and reconciled via the independent list.
	for _, k := range []int{1, 2, 3, 4} {
		led.get(c, k)
	}
	c.Wait()
	assertGateSnapshot(t, c, led, gen, fmt.Sprintf("gen%d beat4-interleaved-reads", gen))

	// Beat 5: one explicit delete of a currently resident candidate (probed
	// with GetTTL, which adds no hit metric), observed as a miss afterwards,
	// followed by a replacement add that fits the freed budget.
	delKey := -1
	for _, k := range []int{8, 7, 6, 5, 4, 3, 2} {
		if _, ok := c.GetTTL(k); ok {
			delKey = k
			break
		}
	}
	require.NotEqualf(t, -1, delKey, "gen %d no resident delete candidate", gen)
	c.Del(delKey)
	led.record(gateDelete, uint64(delKey))
	c.Wait()
	require.Falsef(t, led.get(c, delKey), "gen %d deleted key %d must miss", gen, delKey)
	c.Wait()
	assertGateSnapshot(t, c, led, gen, fmt.Sprintf("gen%d beat5-explicit-delete", gen))

	require.Truef(t, c.Set(12, value(12), 1), "gen %d replacement add key 12", gen)
	led.record(gateAdd, 12)
	c.Wait()
	assertGateSnapshot(t, c, led, gen, fmt.Sprintf("gen%d beat5-replacement-add", gen))

	// At a quiescent point every repeated collection must return the same
	// self-consistent vector: correctness never depends on call order or
	// retry.
	first := c.Metrics.Snapshot()
	for i := 0; i < 16; i++ {
		s := c.Metrics.Snapshot()
		require.Equal(t, first.Generation, s.Generation)
		require.Equal(t, first.Hits, s.Hits, "repeat %d hits", i)
		require.Equal(t, first.Misses, s.Misses, "repeat %d misses", i)
		require.Equal(t, first.KeysAdded, s.KeysAdded, "repeat %d added", i)
		require.Equal(t, first.KeysUpdated, s.KeysUpdated, "repeat %d updated", i)
		require.Equal(t, first.KeysEvicted, s.KeysEvicted, "repeat %d evicted", i)
		require.Equal(t, first.KeysDeleted, s.KeysDeleted, "repeat %d deleted", i)
		require.NoError(t, s.Validate())
	}
}

// TestMetricsSnapshotAcceptanceGate is the master acceptance gate required by
// the task. It must pass via:
//
//	go test -v -run TestMetricsSnapshotAcceptanceGate .
//
// and is also safe to run under -race and repeated -count.
func TestMetricsSnapshotAcceptanceGate(t *testing.T) {
	t.Run("FixedSequenceLedger", func(t *testing.T) {
		led := newMetricsEventLedger()
		c := newMetricsGateCache(t, led)

		// Three full fixed sequences separated by two clears, then a final
		// clear. Each generation's snapshots reconcile independently and the
		// epoch labels never repeat or mix.
		for gen := uint64(0); gen < 3; gen++ {
			runFixedMetricsSequence(t, c, led, gen)
			if gen < 2 {
				led.clearing.Store(true)
				c.Clear()
				led.clearing.Store(false)
				assertZeroSnapshotAfterClear(t, c, gen+1, fmt.Sprintf("after-clear-gen%d", gen))
			}
		}

		led.clearing.Store(true)
		c.Clear()
		led.clearing.Store(false)
		assertZeroSnapshotAfterClear(t, c, 3, "final-clear")

		// The next generation works normally after all the boundaries.
		require.True(t, c.Set(77, 7700, 1))
		c.Wait()
		snap := c.Metrics.Snapshot()
		require.Equal(t, uint64(3), snap.Generation)
		require.Equal(t, uint64(1), snap.KeysAdded)
		require.Equal(t, uint64(0), snap.Hits)
		require.NoError(t, snap.Validate())

		// The independent list recorded the complete fixed script: 25
		// driver/observed events per generation (6 seed adds + 6 beat-2 reads
		// including the value-check Get + 1 update + 9 beat-4 events + 3
		// beat-5 events = 25) plus exactly 3 deterministic pressure-victim
		// callbacks per generation, i.e. 25*3 + 3*3 = 84.
		require.Equal(t, 84, led.eventCount())
		var totalAdds, totalUpdates, totalDeletes, totalPressureEvicts uint64
		for gen := uint64(0); gen < 3; gen++ {
			_, _, adds, updates, evicts, deletes := led.replay(gen)
			totalAdds += adds
			totalUpdates += updates
			totalDeletes += deletes
			totalPressureEvicts += evicts
		}
		require.Equal(t, uint64(36), totalAdds, "12 admitted adds per generation")
		require.Equal(t, uint64(3), totalUpdates, "one overwrite per generation")
		require.Equal(t, uint64(3), totalDeletes, "one explicit delete per generation")
		require.Equal(t, uint64(9), totalPressureEvicts, "three pressure evictions per generation")
		require.Greater(t, led.clearReclaims.Load(), uint64(0),
			"each Clear must reclaim live items through the OnEvict stream")
	})

	t.Run("CollectionCancelAndFailure", func(t *testing.T) {
		led := newMetricsEventLedger()
		c := newMetricsGateCache(t, led)
		for k := 1; k <= 4; k++ {
			require.True(t, c.Set(k, k, 1))
		}
		c.Wait()
		base := c.Metrics.Snapshot()
		require.Equal(t, uint64(4), base.KeysAdded)
		require.Equal(t, uint64(0), base.Generation)

		// An already-canceled context withholds the value and reports both the
		// stable snapshot sentinel and the underlying context error.
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		got, err := c.Metrics.CollectSnapshot(ctx)
		require.ErrorIs(t, err, context.Canceled)
		require.ErrorIs(t, err, ErrMetricsSnapshotCanceled)
		require.Equal(t, MetricsSnapshot{}, got)

		// A deadline already in the past behaves the same way.
		past, pastCancel := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
		defer pastCancel()
		_, err = c.Metrics.CollectSnapshot(past)
		require.ErrorIs(t, err, context.DeadlineExceeded)
		require.ErrorIs(t, err, ErrMetricsSnapshotCanceled)

		// The failed attempts did not touch the counters or the epoch, and a
		// normal collection still succeeds.
		after := c.Metrics.Snapshot()
		require.Equal(t, base.KeysAdded, after.KeysAdded)
		require.Equal(t, base.Generation, after.Generation)

		// The publishing collector keeps its last good snapshot when a
		// collection is canceled.
		col := NewMetricsCollector(c.Metrics)
		s1, err := col.Collect(context.Background())
		require.NoError(t, err)
		latest, ok := col.Latest()
		require.True(t, ok)
		require.Equal(t, s1, latest)

		_, err = col.Collect(ctx)
		require.Error(t, err)
		latest2, ok := col.Latest()
		require.True(t, ok)
		require.Equal(t, s1, latest2, "canceled collection must not publish a replacement")

		// A validator failure is a collection failure: nothing is published,
		// and after the validator recovers the collector works again.
		var failValidation atomic.Bool
		failValidation.Store(true)
		boom := errors.New("report algebra rejected")
		bad := NewMetricsCollectorWithValidator(c.Metrics, func(s MetricsSnapshot) error {
			if failValidation.Load() {
				return boom
			}
			return s.Validate()
		})
		_, err = bad.Collect(context.Background())
		require.ErrorIs(t, err, boom)
		_, ok = bad.Latest()
		require.False(t, ok, "failed validation must not publish half values")

		raw, err := c.Metrics.CollectSnapshot(context.Background())
		require.NoError(t, err)
		require.Equal(t, uint64(4), raw.KeysAdded, "collection must continue after failure")

		failValidation.Store(false)
		s3, err := bad.Collect(context.Background())
		require.NoError(t, err)
		latest3, ok := bad.Latest()
		require.True(t, ok)
		require.Equal(t, s3, latest3)

		// The cache-level entry point honors cancellation as well.
		_, err = c.CollectMetricsSnapshot(ctx)
		require.ErrorIs(t, err, ErrMetricsSnapshotCanceled)
		require.Equal(t, uint64(4), c.MetricsSnapshot().KeysAdded)

		// Nil receivers and a metrics-disabled cache stay safe and zero.
		var nilMetrics *Metrics
		require.Equal(t, MetricsSnapshot{}, nilMetrics.Snapshot())
		z, err := nilMetrics.CollectSnapshot(context.Background())
		require.NoError(t, err)
		require.Equal(t, MetricsSnapshot{}, z)
		nilMetrics.Clear() // must not panic

		var nilCache *Cache[int, int]
		require.Equal(t, MetricsSnapshot{}, nilCache.MetricsSnapshot())
		_, err = nilCache.CollectMetricsSnapshot(context.Background())
		require.NoError(t, err)
	})

	t.Run("ConcurrentClearNoMixedGeneration", func(t *testing.T) {
		led := newMetricsEventLedger()
		c := newMetricsGateCache(t, led)

		const (
			writers           = 4
			perWriter         = 300
			collectors        = 6
			collectIterations = 4000
			clears            = 24
		)

		var wg sync.WaitGroup
		var violationMu sync.Mutex
		var violations []string
		var snapshots atomic.Int64
		addViolation := func(format string, args ...any) {
			violationMu.Lock()
			violations = append(violations, fmt.Sprintf(format, args...))
			violationMu.Unlock()
		}

		// Collectors run a fixed number of same-generation collections so the
		// coverage count is deterministic. Two of them use the context-aware
		// entry point; the rest use the plain Snapshot. Every returned vector
		// is checked for the algebra and generation monotonicity per goroutine.
		for i := 0; i < collectors; i++ {
			wg.Add(1)
			go func(i int) {
				defer wg.Done()
				var lastGen uint64
				for n := 0; n < collectIterations; n++ {
					var s MetricsSnapshot
					var err error
					if i%3 == 0 {
						s, err = c.Metrics.CollectSnapshot(context.Background())
						if err != nil {
							addViolation("CollectSnapshot: %v", err)
							continue
						}
					} else {
						s = c.Metrics.Snapshot()
					}
					snapshots.Add(1)
					if verr := s.Validate(); verr != nil {
						addViolation("snapshot %s: %v", s, verr)
					}
					if s.Generation < lastGen {
						addViolation("generation regressed %d -> %d", lastGen, s.Generation)
					}
					lastGen = s.Generation
					// Yield periodically so the Clear goroutine and writers get
					// scheduled inside the collection loop.
					if n%256 == 0 {
						runtime.Gosched()
					}
				}
			}(i)
		}

		// Writers mix Sets, Gets and explicit Dels over disjoint key ranges.
		for w := 0; w < writers; w++ {
			wg.Add(1)
			go func(w int) {
				defer wg.Done()
				base := w * 100_000
				for i := 0; i < perWriter; i++ {
					k := base + i%200
					_ = c.Set(k, i, 1)
					if i%3 == 0 {
						_, _ = c.Get(k)
					}
					if i%7 == 0 {
						c.Del(k)
					}
					if i%64 == 0 {
						runtime.Gosched()
					}
				}
			}(w)
		}

		// A single clearer performs the generation switches (matching the
		// supported Clear usage: one Clear caller at a time). The short pace
		// keeps the collectors overlapped with many boundaries without using
		// wall-clock deadlines that could make the test flaky.
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < clears; i++ {
				led.clearing.Store(true)
				c.Clear()
				led.clearing.Store(false)
				time.Sleep(time.Millisecond)
			}
		}()

		wg.Wait()
		// Drain every buffered write of the final epoch before the quiescent
		// reconciliation.
		c.Wait()

		violationMu.Lock()
		gotViolations := append([]string(nil), violations...)
		violationMu.Unlock()
		require.Emptyf(t, gotViolations, "mixed-generation/algebra violations under concurrency")
		require.Equal(t, int64(collectors*collectIterations), snapshots.Load(),
			"every collector iteration must return one snapshot")
		require.Equal(t, uint64(clears), c.Metrics.Generation(), "one epoch per Clear")
		require.Greater(t, led.clearReclaims.Load(), uint64(0), "Clear reclamation callbacks observed")

		// Final quiescent vector must satisfy the population algebra exactly.
		snap := c.Metrics.Snapshot()
		require.NoError(t, snap.Validate())
		c.cachePolicy.Lock()
		resident := uint64(len(c.cachePolicy.evict.keyCosts))
		c.cachePolicy.Unlock()
		require.Equal(t, resident, snap.KeysAdded-snap.KeysEvicted,
			"final population algebra after concurrent clears")
	})

	t.Run("SingleCounterCompatibility", func(t *testing.T) {
		led := newMetricsEventLedger()
		c := newMetricsGateCache(t, led)
		for k := 1; k <= 5; k++ {
			require.True(t, c.Set(k, k, 1))
		}
		c.Wait()
		led.get(c, 1)
		led.get(c, 2)
		led.get(c, 999)
		c.Wait()

		snap := c.Metrics.Snapshot()
		require.Equal(t, c.Metrics.Hits(), snap.Hits)
		require.Equal(t, c.Metrics.Misses(), snap.Misses)
		require.Equal(t, c.Metrics.KeysAdded(), snap.KeysAdded)
		require.Equal(t, c.Metrics.KeysUpdated(), snap.KeysUpdated)
		require.Equal(t, c.Metrics.KeysEvicted(), snap.KeysEvicted)
		require.Equal(t, c.Metrics.KeysDeleted(), snap.KeysDeleted)
		require.Equal(t, c.Metrics.Ratio(), snap.HitRatio())
		// The legacy String representation still works and includes the new
		// delete field.
		require.Contains(t, c.Metrics.String(), "keys-deleted:")
		require.Contains(t, snap.String(), "generation=0")
	})
}

// TestMetricsSnapshotDirectCounters checks the snapshot read path against
// hand-populated sharded counters, including sequence monotonicity, the ratio
// derivation and the nil receiver contract.
func TestMetricsSnapshotDirectCounters(t *testing.T) {
	m := newMetrics()
	m.add(hit, 1, 3)
	m.add(hit, 2, 2)
	m.add(miss, 3, 1)
	m.add(keyAdd, 4, 7)
	m.add(keyUpdate, 5, 2)
	m.add(keyEvict, 6, 4)
	m.add(keyDelete, 6, 1) // same hash slot family as the eviction above
	m.add(costAdd, 7, 100)
	m.add(costEvict, 8, 40)
	m.add(dropSets, 9, 1)
	m.add(rejectSets, 10, 2)
	m.add(dropGets, 11, 3)
	m.add(keepGets, 12, 4)

	s := m.Snapshot()
	require.Equal(t, uint64(0), s.Generation)
	require.Equal(t, uint64(1), s.Sequence)
	require.Equal(t, uint64(5), s.Hits)
	require.Equal(t, uint64(1), s.Misses)
	require.Equal(t, uint64(7), s.KeysAdded)
	require.Equal(t, uint64(2), s.KeysUpdated)
	require.Equal(t, uint64(4), s.KeysEvicted)
	require.Equal(t, uint64(1), s.KeysDeleted)
	require.Equal(t, uint64(3), s.RemovedByEviction())
	require.Equal(t, uint64(100), s.CostAdded)
	require.Equal(t, uint64(40), s.CostEvicted)
	require.Equal(t, uint64(1), s.SetsDropped)
	require.Equal(t, uint64(2), s.SetsRejected)
	require.Equal(t, uint64(3), s.GetsDropped)
	require.Equal(t, uint64(4), s.GetsKept)
	require.Equal(t, uint64(6), s.GetsTotal())
	require.InDelta(t, 5.0/6.0, s.HitRatio(), 1e-12)
	require.NoError(t, s.Validate())
	require.Contains(t, s.String(), "keys-deleted=1")

	// A second collection gets a new sequence but identical counter values;
	// the returned value is an independent copy.
	s2 := m.Snapshot()
	require.Equal(t, uint64(2), s2.Sequence)
	require.Equal(t, s.Hits, s2.Hits)
	s.Hits = 999
	require.Equal(t, uint64(5), m.Snapshot().Hits, "snapshot must be a value copy")

	// Clear is the generation boundary: epoch advances and the vector resets.
	m.Clear()
	s3 := m.Snapshot()
	require.Equal(t, uint64(1), s3.Generation)
	require.Zero(t, s3.Hits)
	require.Zero(t, s3.KeysEvicted)
	require.Zero(t, s3.KeysDeleted)
	require.NoError(t, s3.Validate())
	require.Equal(t, uint64(1), m.Generation())

	// CollectSnapshot on a live metrics object returns the same coherent
	// vector and honors a live context.
	live, err := m.CollectSnapshot(context.Background())
	require.NoError(t, err)
	require.Equal(t, s3.Generation, live.Generation)
}

// TestMetricsCollectorNilAndDisabled covers the collector's defensive paths
// and the cache-level snapshot on a metrics-disabled cache.
func TestMetricsCollectorNilAndDisabled(t *testing.T) {
	col := NewMetricsCollector(nil)
	snap, err := col.Collect(context.Background())
	require.NoError(t, err)
	require.Equal(t, MetricsSnapshot{}, snap)
	latest, ok := col.Latest()
	require.True(t, ok)
	require.Equal(t, MetricsSnapshot{}, latest)

	var nilCol *MetricsCollector
	_, err = nilCol.Collect(context.Background())
	require.Error(t, err)
	_, ok = nilCol.Latest()
	require.False(t, ok)

	c, err := NewCache(&Config[int, int]{
		NumCounters: 100,
		MaxCost:     10,
		BufferItems: 64,
		Metrics:     false,
	})
	require.NoError(t, err)
	defer c.Close()
	require.Nil(t, c.Metrics)
	require.Equal(t, MetricsSnapshot{}, c.MetricsSnapshot())
	_, err = c.CollectMetricsSnapshot(context.Background())
	require.NoError(t, err)

	// The ordinary (nil-metrics) single-count paths keep working.
	v, ok := c.Get(1)
	require.False(t, ok)
	require.Zero(t, v)
}
