/*
 * SPDX-FileCopyrightText: © 2017-2025 Istari Digital, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */

package ristretto

import (
	"errors"
	"math"
	"math/big"
	"math/rand"
	"sync"
	"testing"

	"github.com/dgraph-io/ristretto/v2/z"
	"github.com/stretchr/testify/require"
)

// ovfLedger is an independent, mutex-protected book of the capacity state the
// cache is expected to hold. Tests reconcile the cache's own (possibly
// overflow-prone in the baseline) accounting against this ledger instead of
// trusting the cache numbers.
type ovfLedger struct {
	mu      sync.Mutex
	maxCost int64
	costs   map[uint64]int64
}

func newOvfLedger(maxCost int64) *ovfLedger {
	return &ovfLedger{maxCost: maxCost, costs: make(map[uint64]int64)}
}

func (l *ovfLedger) add(key uint64, cost int64) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.costs[key] = cost
}

func (l *ovfLedger) remove(key uint64) {
	l.mu.Lock()
	defer l.mu.Unlock()
	delete(l.costs, key)
}

func (l *ovfLedger) snapshot() map[uint64]int64 {
	l.mu.Lock()
	defer l.mu.Unlock()
	out := make(map[uint64]int64, len(l.costs))
	for k, v := range l.costs {
		out[k] = v
	}
	return out
}

// totalExact returns the exact sum of ledger costs using arbitrary precision,
// so a near-int64-bound sequence cannot make the oracle itself wrap.
func (l *ovfLedger) totalExact() *big.Int {
	l.mu.Lock()
	defer l.mu.Unlock()
	sum := new(big.Int)
	for _, cost := range l.costs {
		sum.Add(sum, big.NewInt(cost))
	}
	return sum
}

func ovfHash[K z.Key](k K) uint64 {
	h, _ := z.KeyToHash[K](k)
	return h
}

// requireOVF35PolicyLedger reconciles the policy's raw ledger with the independent
// book: exact key set, exact per-key costs and exact cumulative used.
func requireOVF35PolicyLedger(t *testing.T, p *defaultPolicy[int], led *ovfLedger) {
	t.Helper()
	p.Lock()
	got := make(map[uint64]int64, len(p.evict.keyCosts))
	for k, c := range p.evict.keyCosts {
		got[k] = c
	}
	used := p.evict.used
	p.Unlock()

	want := led.snapshot()
	require.Equal(t, want, got, "resident key-cost map must match the independent ledger")

	wantTotal := led.totalExact()
	require.True(t, wantTotal.IsInt64(), "ledger total in this scenario must fit int64, got %s", wantTotal.String())
	require.Equal(t, wantTotal.Int64(), used, "used=%d must equal exact ledger total %s without wrap", used, wantTotal.String())
	require.GreaterOrEqual(t, used, int64(0), "used must never be negative")
}

// TestOVF35PolicyFixedSample drives the exact fixed sample at the policy
// layer (synchronous and deterministic): budget near the int64 upper bound,
// near-boundary writes, one single over-limit request, a corrected retry,
// multiple small costs and deletion. Every admission result, resident key and
// metric is reconciled with the independent ledger.
func TestOVF35PolicyFixedSample(t *testing.T) {
	const M = int64(math.MaxInt64)
	const C = M - 1024 // budget sits 1024 below the int64 ceiling

	p := newDefaultPolicy[int](10_000, C)
	metrics := newMetrics()
	p.CollectMetrics(metrics)
	t.Cleanup(p.Close)

	led := newOvfLedger(C)

	// ---- Phase 1: two near-upper-bound writes that fill the budget ----
	a := C / 2
	b := C - a - 256 // a+b == C-256, leaving exactly 256 free
	require.Less(t, b, a)

	victims, added, err := p.AddWithError(1, a)
	require.NoError(t, err)
	require.True(t, added)
	require.Nil(t, victims)
	led.add(1, a)

	victims, added, err = p.AddWithError(2, b)
	require.NoError(t, err)
	require.True(t, added)
	require.Nil(t, victims)
	led.add(2, b)

	requireOVF35PolicyLedger(t, p, led)
	require.Equal(t, int64(256), p.Cap())
	require.Equal(t, uint64(C-256), metrics.CostAdded())
	require.Equal(t, uint64(0), metrics.CostEvicted())
	require.Equal(t, uint64(0), metrics.KeysEvicted())

	// Snapshot the counters and candidate map before the over-limit attempt.
	beforeCostAdd := metrics.CostAdded()
	beforeCostEvict := metrics.CostEvicted()
	beforeKeyEvict := metrics.KeysEvicted()
	beforeReject := metrics.SetsRejected()
	beforeKeyUpdate := metrics.KeysUpdated()
	beforeMap := led.snapshot()

	// ---- Phase 2: a single over-limit request at the int64 ceiling ----
	// C < M, so cost=M is strictly over budget. It must fail with the stable
	// sentinel and change nothing.
	victims, added, err = p.AddWithError(3, M)
	require.ErrorIs(t, err, ErrCostExceedsMaxCost)
	require.ErrorIs(t, err, ErrMaxCostExceeded)
	require.ErrorIs(t, err, ErrCostTooLarge)
	require.ErrorIs(t, err, ErrCostExceedsCapacity)
	require.False(t, added)
	require.Nil(t, victims)

	// The legacy two-result entry keeps its compatibility contract.
	victims, added = p.Add(3, M)
	require.False(t, added)
	require.Nil(t, victims)

	// No existing item, counter or candidate key may have changed.
	requireOVF35PolicyLedger(t, p, led)
	require.Equal(t, beforeMap, led.snapshot())
	require.Equal(t, beforeCostAdd, metrics.CostAdded())
	require.Equal(t, beforeCostEvict, metrics.CostEvicted())
	require.Equal(t, beforeKeyEvict, metrics.KeysEvicted())
	require.Equal(t, beforeReject, metrics.SetsRejected())
	require.Equal(t, beforeKeyUpdate, metrics.KeysUpdated())
	require.Equal(t, int64(256), p.Cap())
	p.Lock()
	require.NotContains(t, p.evict.keyCosts, uint64(3))
	p.Unlock()

	// A negative cost is an invalid-domain rejection, also side-effect free.
	_, added, err = p.AddWithError(4, -1)
	require.ErrorIs(t, err, ErrInvalidCost)
	require.False(t, added)
	requireOVF35PolicyLedger(t, p, led)

	// ---- Phase 3: correct the over-limit key's cost and retry ----
	// 128 fits in the 256 free; the same key (3) is admitted on retry.
	victims, added, err = p.AddWithError(3, 128)
	require.NoError(t, err)
	require.True(t, added)
	require.Nil(t, victims)
	led.add(3, 128)
	requireOVF35PolicyLedger(t, p, led)
	require.Equal(t, int64(128), p.Cap())
	require.Equal(t, uint64(C-128), metrics.CostAdded())

	// ---- Phase 4: multiple small costs, all fitting the remaining room ----
	smallTotal := int64(0)
	for k := uint64(10); k < 20; k++ {
		const small = int64(5)
		victims, added, err = p.AddWithError(k, small)
		require.NoError(t, err)
		require.True(t, added, "small key %d should be admitted", k)
		require.Nil(t, victims)
		led.add(k, small)
		smallTotal += small
	}
	require.Equal(t, int64(50), smallTotal)
	requireOVF35PolicyLedger(t, p, led)
	// Free room after: 128 - 50 = 78.
	require.Equal(t, int64(78), p.Cap())
	require.Equal(t, uint64(C-128+50), metrics.CostAdded())
	require.Equal(t, uint64(0), metrics.CostEvicted())

	// ---- Phase 5: deletion releases exactly the deleted cost ----
	p.Del(2) // key 2 cost b
	led.remove(2)
	requireOVF35PolicyLedger(t, p, led)
	require.False(t, p.Has(2))
	// used dropped by exactly b; Cap grew by b.
	require.Equal(t, int64(78)+b, p.Cap())
	require.Equal(t, uint64(b), metrics.CostEvicted())
	require.Equal(t, uint64(1), metrics.KeysEvicted())

	p.Del(1) // key 1 cost a
	led.remove(1)
	requireOVF35PolicyLedger(t, p, led)
	require.False(t, p.Has(1))
	require.Equal(t, int64(78)+b+a, p.Cap())
	require.Equal(t, uint64(a+b), metrics.CostEvicted())
	require.Equal(t, uint64(2), metrics.KeysEvicted())

	// Deleting an absent key is a no-op for the ledger and counters.
	costEvictBefore := metrics.CostEvicted()
	keyEvictBefore := metrics.KeysEvicted()
	p.Del(999)
	require.Equal(t, costEvictBefore, metrics.CostEvicted())
	require.Equal(t, keyEvictBefore, metrics.KeysEvicted())

	// ---- Phase 6: clear resets cumulative accounting with no residue/wrap ----
	p.Clear()
	led.costs = map[uint64]int64{}
	requireOVF35PolicyLedger(t, p, led)
	require.Equal(t, int64(C), p.Cap())
	p.Lock()
	require.Equal(t, int64(0), p.evict.used)
	require.Empty(t, p.evict.keyCosts)
	p.Unlock()
}

// TestOVF35BoundaryEvictionLedger makes the eviction path deterministic by
// warming TinyLFU counts: the cheap resident key is the unique minimum and is
// evicted to make room for a boundary-scale incoming cost. It reconciles the
// victims, used and metrics against the ledger.
func TestOVF35BoundaryEvictionLedger(t *testing.T) {
	const M = int64(math.MaxInt64)
	const C = M - 100

	p := newDefaultPolicy[int](1000, C)
	metrics := newMetrics()
	p.CollectMetrics(metrics)
	t.Cleanup(p.Close)

	led := newOvfLedger(C)
	k1Cost := C / 2
	k2Cost := C - k1Cost - 10 // k1+k2 = C-10, 10 room

	_, added, err := p.AddWithError(1, k1Cost)
	require.NoError(t, err)
	require.True(t, added)
	led.add(1, k1Cost)

	_, added, err = p.AddWithError(2, k2Cost)
	require.NoError(t, err)
	require.True(t, added)
	led.add(2, k2Cost)

	// Give key 1 a high frequency so key 2 (untouched, estimate 0) is the
	// unique minimum in the two-key sample.
	p.Lock()
	for i := 0; i < 5; i++ {
		p.admit.Increment(1)
	}
	p.Unlock()

	// Incoming key 3 has cost 1000 and zero hits; the loop evicts key 2
	// (the min-hit candidate with 0 hits; tie 0 < 0 is false so it is
	// selected and deleted), then fits.
	victims, added, err := p.AddWithError(3, 1000)
	require.NoError(t, err)
	require.True(t, added)
	require.Len(t, victims, 1)
	require.Equal(t, uint64(2), victims[0].Key)
	require.Equal(t, k2Cost, victims[0].Cost)

	led.remove(2)
	led.add(3, 1000)
	requireOVF35PolicyLedger(t, p, led)
	require.Equal(t, k1Cost+1000, p.evict.used)

	// Metrics must carry the exact deltas. The gross CostAdded sum can exceed
	// MaxInt64 because it counts every admission (including evicted ones), so
	// it is compared as uint64 modulo 2^64; CostEvicted here is a single
	// boundary-scale cost and must reinterpret as the exact positive int64.
	wantCostAdded := new(big.Int).Add(big.NewInt(k1Cost), big.NewInt(k2Cost))
	wantCostAdded.Add(wantCostAdded, big.NewInt(1000))
	require.Equal(t, new(big.Int).And(wantCostAdded, new(big.Int).SetUint64(^uint64(0))).Uint64(),
		metrics.CostAdded())
	require.Equal(t, k2Cost, int64(metrics.CostEvicted()))
	require.Equal(t, uint64(1), metrics.KeysEvicted())

	// Deleting the remaining boundary key releases its exact cost.
	p.Del(1)
	led.remove(1)
	requireOVF35PolicyLedger(t, p, led)
	require.Equal(t, int64(1000), p.evict.used)
	require.Equal(t, uint64(k1Cost+k2Cost), metrics.CostEvicted())
}

// TestOVF35CacheFixedSample exercises the full Cache pipeline with the
// synchronous error entry point and callback ledgers, including deletion and
// close. This is the end-to-end counterpart of the policy fixed sample.
func TestOVF35CacheFixedSample(t *testing.T) {
	const M = int64(math.MaxInt64)
	const C = M - 1024

	var cbMu sync.Mutex
	var evictedKeys []uint64
	var rejected int

	c, err := NewCache(&Config[int, int]{
		NumCounters:        10_000,
		MaxCost:            C,
		BufferItems:        64,
		IgnoreInternalCost: true,
		Metrics:            true,
		OnEvict: func(item *Item[int]) {
			cbMu.Lock()
			evictedKeys = append(evictedKeys, item.Key)
			cbMu.Unlock()
		},
		OnReject: func(_ *Item[int]) {
			cbMu.Lock()
			rejected++
			cbMu.Unlock()
		},
	})
	require.NoError(t, err)

	h := func(k int) uint64 { return ovfHash(k) }

	a := C / 2
	b := C - a - 256

	// Near-boundary writes through the new synchronous entry.
	require.NoError(t, c.SetWithError(1, 101, a))
	ok, err := c.SetChecked(2, 202, b)
	require.NoError(t, err)
	require.True(t, ok)

	require.Equal(t, int64(256), c.RemainingCost())
	require.Equal(t, uint64(C-256), c.Metrics.CostAdded())

	// Single over-limit: stable error, no callback, no state/counter change.
	err = c.SetWithError(3, 303, M)
	require.ErrorIs(t, err, ErrCostExceedsMaxCost)
	ok, err = c.SetChecked(3, 303, M)
	require.ErrorIs(t, err, ErrCostExceedsMaxCost)
	require.False(t, ok)

	cbMu.Lock()
	require.Equal(t, 0, rejected, "hard over-limit must not invoke OnReject for the sync entry")
	require.Empty(t, evictedKeys, "hard over-limit must not trigger eviction callbacks")
	cbMu.Unlock()

	require.Equal(t, int64(256), c.RemainingCost())
	require.Equal(t, uint64(C-256), c.Metrics.CostAdded())
	require.Equal(t, uint64(0), c.Metrics.KeysEvicted())
	_, resident := c.cachePolicy.evict.keyCosts[h(3)]
	require.False(t, resident)

	// Corrected retry of the same key with a fitting cost.
	ok, err = c.SetChecked(3, 303, 128)
	require.NoError(t, err)
	require.True(t, ok)
	require.Equal(t, int64(128), c.RemainingCost())

	// Multiple small costs.
	for k := 10; k < 20; k++ {
		require.NoError(t, c.SetWithError(k, k*10, 5))
	}
	require.Equal(t, int64(78), c.RemainingCost())

	// Resident keys are exactly the ledger set and values are visible.
	wantValues := map[int]int{1: 101, 2: 202, 3: 303}
	for k := 1; k <= 3; k++ {
		v, ok := c.Get(k)
		require.True(t, ok, "key %d must be resident", k)
		require.Equal(t, wantValues[k], v)
	}
	for k := 10; k < 20; k++ {
		v, ok := c.Get(k)
		require.True(t, ok, "small key %d must be resident", k)
		require.Equal(t, k*10, v)
	}
	_, ok = c.Get(999)
	require.False(t, ok)

	// Metrics algebra agrees with the independent cost book.
	require.Equal(t, uint64(C-78), c.Metrics.CostAdded())
	require.Equal(t, uint64(0), c.Metrics.CostEvicted())
	require.Equal(t, uint64(13), c.Metrics.KeysAdded()) // 1,2,3 + ten small
	require.Equal(t, uint64(0), c.Metrics.SetsRejected())

	// Deletion phase: explicit Del is ordered through the set buffer; Wait
	// flushes it and the policy accounting.
	c.Del(1)
	c.Del(2)
	c.Del(3)
	c.Wait()

	// Only the ten small keys remain: used = 50, remaining = C-50.
	require.Equal(t, C, c.MaxCost())
	require.Equal(t, int64(C)-50, c.RemainingCost())
	c.cachePolicy.Lock()
	require.Equal(t, int64(50), c.cachePolicy.evict.used)
	require.Len(t, c.cachePolicy.evict.keyCosts, 10)
	c.cachePolicy.Unlock()
	require.Equal(t, uint64(a+b+128), c.Metrics.CostEvicted())
	require.Equal(t, uint64(3), c.Metrics.KeysEvicted())

	// Close: Clear resets policy ledger and metrics; store Clear emits the
	// remaining keys through OnEvict. Afterwards no cumulative cost remains
	// and nothing has wrapped.
	c.Close()

	c.cachePolicy.Lock()
	require.Equal(t, int64(0), c.cachePolicy.evict.used)
	require.Empty(t, c.cachePolicy.evict.keyCosts)
	c.cachePolicy.Unlock()
	require.Equal(t, int64(C), c.RemainingCost())
	if c.Metrics != nil {
		require.Equal(t, uint64(0), c.Metrics.CostAdded())
		require.Equal(t, uint64(0), c.Metrics.CostEvicted())
	}

	cbMu.Lock()
	defer cbMu.Unlock()
	require.Len(t, evictedKeys, 10)
	want := make(map[uint64]struct{}, 10)
	for k := 10; k < 20; k++ {
		want[h(k)] = struct{}{}
	}
	got := make(map[uint64]struct{}, len(evictedKeys))
	for _, k := range evictedKeys {
		got[k] = struct{}{}
	}
	require.Equal(t, want, got)
}

// TestOVF35InternalCostWrap ensures the default internal-cost surcharge can
// no longer wrap a near-boundary user cost into a negative effective cost:
// the synchronous entry reports the stable over-limit error with zero state
// change, while ordinary small Set calls and their bool return stay compatible.
func TestOVF35InternalCostWrap(t *testing.T) {
	const M = int64(math.MaxInt64)

	c, err := NewCache(&Config[int, int]{
		NumCounters: 1000,
		MaxCost:     M,
		BufferItems: 64,
		Metrics:     true,
	})
	require.NoError(t, err)

	// M-10 + itemSize(56 on amd64) exceeds MaxInt64 and used to wrap negative.
	require.Greater(t, int64(itemSize), int64(0))
	err = c.SetWithError(1, 1, M-10)
	require.ErrorIs(t, err, ErrCostExceedsMaxCost)

	c.cachePolicy.Lock()
	require.Equal(t, int64(0), c.cachePolicy.evict.used)
	require.Empty(t, c.cachePolicy.evict.keyCosts)
	c.cachePolicy.Unlock()
	require.Equal(t, int64(M), c.RemainingCost())

	// Ordinary small-budget Set keeps returning true and becomes visible,
	// with the internal cost accounted exactly.
	require.True(t, c.Set(2, 2, 10))
	c.Wait()
	v, ok := c.Get(2)
	require.True(t, ok)
	require.Equal(t, 2, v)
	require.Equal(t, M-(10+itemSize), c.RemainingCost())

	// Legacy Set on a boundary-scale cost also stays on the safe ledger.
	require.True(t, c.Set(3, 3, M-itemSize)) // effective cost exactly M
	c.Wait()
	_, ok = c.Get(3)
	require.True(t, ok)
	require.Equal(t, int64(0), c.RemainingCost())

	c.Close()
}

// TestOVF35NegativeCostRejectedAtCache covers the domain guard through the
// synchronous Cache entry.
func TestOVF35NegativeCostRejectedAtCache(t *testing.T) {
	c, err := NewCache(&Config[int, int]{
		NumCounters:        100,
		MaxCost:            1000,
		BufferItems:        64,
		IgnoreInternalCost: true,
	})
	require.NoError(t, err)
	defer c.Close()

	_, err = c.SetChecked(1, 1, -7)
	require.ErrorIs(t, err, ErrInvalidCost)
	require.Equal(t, int64(1000), c.RemainingCost())

	// A normal write after the rejected one works.
	require.NoError(t, c.SetWithError(2, 2, 40))
	v, ok := c.Get(2)
	require.True(t, ok)
	require.Equal(t, 2, v)
}

// TestOVF35LedgerInvariantFuzz hammers the policy with a deterministic mix
// of boundary-scale and small costs plus deletions, reconciling the raw
// cumulative ledger against an arbitrary-precision book after every step.
func TestOVF35LedgerInvariantFuzz(t *testing.T) {
	const C = int64(math.MaxInt64) - 4096
	p := newDefaultPolicy[int](4096, C)
	p.CollectMetrics(newMetrics())
	t.Cleanup(p.Close)

	rng := rand.New(rand.NewSource(35035))
	led := newOvfLedger(C)
	costChoices := []int64{1, 2, 7, 50, 1000, C / 2, C/2 + 1, C - 1, C, math.MaxInt64}

	var nextKey uint64 = 1
	resident := map[uint64]bool{}
	for step := 0; step < 3000; step++ {
		switch rng.Intn(10) {
		case 0, 1, 2: // delete a random resident key
			if len(resident) == 0 {
				continue
			}
			idx := rng.Intn(len(resident))
			var key uint64
			for k := range resident {
				if idx == 0 {
					key = k
					break
				}
				idx--
			}
			p.Del(key)
			led.remove(key)
			delete(resident, key)
		default: // add a unique key with a chosen cost
			key := nextKey
			nextKey++
			cost := costChoices[rng.Intn(len(costChoices))]
			if rng.Intn(3) == 0 {
				cost = int64(rng.Int63()) // uniformly random non-negative int64
			}
			victims, added, err := p.AddWithError(key, cost)
			if errors.Is(err, ErrCostExceedsMaxCost) || errors.Is(err, ErrInvalidCost) {
				require.False(t, added)
				require.Nil(t, victims)
				continue
			}
			require.NoError(t, err)
			// The policy may have evicted resident keys to make room; apply
			// those events to the independent book before reconciling.
			for _, v := range victims {
				led.remove(v.Key)
				delete(resident, v.Key)
			}
			if added {
				led.add(key, cost)
				resident[key] = true
			}
		}

		// Reconcile every step; the exact ledger total must equal used and the
		// map must agree. The admission invariant keeps the total within C for
		// unique keys, so no wrap is possible.
		p.Lock()
		used := p.evict.used
		mapTotal := new(big.Int)
		for _, c := range p.evict.keyCosts {
			mapTotal.Add(mapTotal, big.NewInt(c))
		}
		p.Unlock()
		require.Equal(t, mapTotal.String(), led.totalExact().String(),
			"step %d: key-cost map diverged from ledger", step)
		require.True(t, mapTotal.IsInt64(), "step %d: map total left int64 domain", step)
		require.Equal(t, mapTotal.Int64(), used, "step %d: used wrapped or drifted", step)
		require.GreaterOrEqual(t, used, int64(0), "step %d: negative used", step)
		require.LessOrEqual(t, used, C, "step %d: used %d exceeded budget %d", step, used, C)
	}

	p.Clear()
}

// TestOVF35CheckedArithmetic covers the no-wrap primitives directly.
func TestOVF35CheckedArithmetic(t *testing.T) {
	if v, ok := checkedAddInt64(math.MaxInt64, 1); ok || v != math.MaxInt64 {
		t.Fatalf("MaxInt64+1 should saturate and report overflow, got %d %v", v, ok)
	}
	if v, ok := checkedAddInt64(math.MinInt64, -1); ok || v != math.MinInt64 {
		t.Fatalf("MinInt64-1 should saturate and report overflow, got %d %v", v, ok)
	}
	if v, ok := checkedAddInt64(100, 200); !ok || v != 300 {
		t.Fatalf("normal add failed: %d %v", v, ok)
	}
	if v, ok := checkedSubInt64(math.MinInt64, 1); ok || v != math.MinInt64 {
		t.Fatalf("MinInt64-1 should saturate and report overflow, got %d %v", v, ok)
	}
	if v, ok := checkedSubInt64(10, 3); !ok || v != 7 {
		t.Fatalf("normal sub failed: %d %v", v, ok)
	}

	e := newSampledLFU(math.MaxInt64, 100)
	e.add(1, math.MaxInt64)
	require.Equal(t, int64(math.MaxInt64), e.used)
	require.Equal(t, int64(0), e.roomAvailable())
	// Exact deficit M-M-1 = -1 (representable, no wrap).
	require.Equal(t, int64(-1), e.roomLeft(1))
	e.del(1)
	require.Equal(t, int64(0), e.used)

	// A genuinely unrepresentable deficit saturates at MinInt64 instead of
	// wrapping into a misleading positive room.
	e2 := newSampledLFU(math.MinInt64, 100)
	require.Equal(t, int64(math.MinInt64), e2.roomAvailable())
	require.Equal(t, int64(math.MinInt64), e2.roomLeft(1))
}
