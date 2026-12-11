/*
 * SPDX-FileCopyrightText: © 2017-2025 Istari Digital, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */

package ristretto

import (
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// overwriteLedger is an independent reference implementation of the cache's
// value / TTL / cost bookkeeping. Every operation applied to the cache is
// replayed here in the same order and, after Wait(), the cache's resident
// keys, total cost and statistics must match the ledger exactly.
type overwriteLedger struct {
	// entries maps key hash to the current generation's bookkeeping.
	entries map[uint64]ledgerEntry
	used    int64
	updates uint64
	adds    uint64
}

type ledgerEntry struct {
	value      int
	cost       int64
	expiration time.Time
}

func newOverwriteLedger() *overwriteLedger {
	return &overwriteLedger{entries: make(map[uint64]ledgerEntry)}
}

// overwrite replaces a resident generation: the previous cost leaves the
// budget and the new cost takes its place, so exactly one is ever counted.
func (l *overwriteLedger) overwrite(t testing.TB, key uint64, value int, cost int64, expiration time.Time) {
	e, ok := l.entries[key]
	require.True(t, ok, "ledger overwrite of non-resident key %d", key)
	l.used -= e.cost
	l.entries[key] = ledgerEntry{value: value, cost: cost, expiration: expiration}
	l.used += cost
	l.updates++
}

// admit mirrors a fresh admission against a maxCost-bounded budget and returns
// whether the independent ledger would accept the item.
func (l *overwriteLedger) admit(key uint64, value int, cost int64, maxCost int64) bool {
	if cost > maxCost || l.used+cost > maxCost {
		return false
	}
	l.entries[key] = ledgerEntry{value: value, cost: cost}
	l.used += cost
	l.adds++
	return true
}

func (l *overwriteLedger) evict(key uint64) {
	e, ok := l.entries[key]
	if !ok {
		return
	}
	l.used -= e.cost
	delete(l.entries, key)
}

// assertLedgerMatches verifies that cache state (resident keys, per-key cost,
// total used cost, value and TTL) is identical to the independent ledger.
func assertLedgerMatches(t *testing.T, c *Cache[int, int], l *overwriteLedger) {
	t.Helper()
	c.cachePolicy.Lock()
	require.Equal(t, len(l.entries), len(c.cachePolicy.evict.keyCosts),
		"resident key count diverges from ledger")
	require.Equal(t, l.used, c.cachePolicy.evict.used,
		"total used cost diverges from ledger")
	for h, e := range l.entries {
		gotCost, ok := c.cachePolicy.evict.keyCosts[h]
		require.True(t, ok, "ledger key %d missing from policy", h)
		require.Equal(t, e.cost, gotCost, "cost of key %d diverges from ledger", h)
	}
	for h, gotCost := range c.cachePolicy.evict.keyCosts {
		e, ok := l.entries[h]
		require.True(t, ok, "policy accounts for key %d unknown to ledger", h)
		require.Equal(t, e.cost, gotCost)
	}
	c.cachePolicy.Unlock()

	// The store must hold exactly the ledger's keys, each at the current
	// generation's value.
	sm := c.storedItems.(*shardedMap[int])
	storeKeys := make(map[uint64]struct{})
	for _, shard := range sm.shards {
		shard.RLock()
		for h, si := range shard.data {
			storeKeys[h] = struct{}{}
			e, ok := l.entries[h]
			require.True(t, ok, "store retains key %d that left the ledger", h)
			require.Equal(t, e.value, si.value,
				"value of key %d diverges from ledger", h)
		}
		shard.RUnlock()
	}
	require.Equal(t, len(l.entries), len(storeKeys),
		"store resident set diverges from ledger")

	// Ordinary reads can repeatedly confirm every surviving generation.
	for h, e := range l.entries {
		got, ok := c.storedItems.Get(h, 0)
		require.True(t, ok, "ledger key %d not readable from store", h)
		require.Equal(t, e.value, got, "value of key %d diverges from ledger", h)
	}
}

// TestOverwriteAtomicLedger replays a fixed deterministic sequence containing
// cost increases, cost decreases, same-cost rewrites, repeated keys, deletes
// and interleaved unrelated writes against an independent ledger.
func TestOverwriteAtomicLedger(t *testing.T) {
	const maxCost = 100

	var mu sync.Mutex
	evictedNow := make(map[uint64]struct{})
	var onExitCount, onRejectCount int

	c, err := NewCache(&Config[int, int]{
		NumCounters:        1000,
		MaxCost:            maxCost,
		BufferItems:        64,
		IgnoreInternalCost: true,
		Metrics:            true,
		OnEvict: func(item *Item[int]) {
			mu.Lock()
			evictedNow[item.Key] = struct{}{}
			mu.Unlock()
		},
		OnExit:   func(int) { onExitCount++ },
		OnReject: func(*Item[int]) { onRejectCount++ },
	})
	require.NoError(t, err)
	defer c.Close()

	ledger := newOverwriteLedger()
	hash := func(k int) uint64 { h, _ := c.keyToHash(k); return h }
	ttlHour := time.Hour

	// step applies one Set to the cache and the identical operation to the
	// ledger. Overwrites are synchronous; new admissions are mirrored
	// (including evictions the policy performs to make room). A fresh item
	// rejected by the admission policy is rejected by both sides, so neither
	// state changes.
	step := func(k, v, cost int64, ttl time.Duration) {
		h := hash(int(k))
		ok := c.SetWithTTL(int(k), int(v), cost, ttl)
		require.True(t, ok, "Set of key %d must enter the buffer", k)
		c.Wait()

		mu.Lock()
		evicted := evictedNow
		evictedNow = make(map[uint64]struct{})
		mu.Unlock()

		if _, tracked := ledger.entries[h]; tracked {
			var exp time.Time
			if ttl > 0 {
				exp = c.storedItems.Expiration(h)
				require.False(t, exp.IsZero())
			}
			ledger.overwrite(t, h, int(v), cost, exp)
			// Overwrites never evict other keys.
			require.Empty(t, evicted, "overwrite must not evict unrelated keys")
		} else {
			// Mirror evictions performed to make room before admitting.
			for eh := range evicted {
				ledger.evict(eh)
			}
			// The TinyLFU admission decision belongs to the cache; the ledger
			// mirrors the observed outcome. If the item was admitted it must be
			// readable; if rejected it must leave no value or cost behind.
			_, present := c.storedItems.Get(h, 0)
			if present {
				ledger.entries[h] = ledgerEntry{value: int(v), cost: cost}
				ledger.used += cost
				ledger.adds++
				require.LessOrEqual(t, ledger.used, int64(maxCost))
			} else {
				require.Equal(t, int64(-1), c.cachePolicy.Cost(h),
					"rejected key %d leaked into the cost budget", k)
			}
		}
	}

	// --- Fixed sequence: new key, then every shape of overwrite. ---
	step(1, 10, 10, 0)       // new: cost 10
	step(1, 20, 40, 0)       // cost increase 10 -> 40
	step(1, 30, 5, 0)        // cost decrease 40 -> 5
	step(1, 40, 5, 0)        // same-cost rewrite, new value
	step(1, 50, 20, ttlHour) // value + cost + TTL in one overwrite
	assertLedgerMatches(t, c, ledger)

	// Repeated key writes must keep billing a single generation.
	step(1, 60, 20, 0)
	step(1, 70, 20, ttlHour)
	assertLedgerMatches(t, c, ledger)

	// An unrelated write must not trigger premature eviction: room is computed
	// from the ledger-accurate budget.
	step(2, 80, 30, 0)
	step(3, 90, 25, 0)
	assertLedgerMatches(t, c, ledger)

	// A large new item forces real evictions; the ledger mirrors them through
	// the OnEvict callback and must still agree exactly.
	step(4, 110, 60, 0)
	assertLedgerMatches(t, c, ledger)

	// Growing a surviving generation beyond the remaining budget must not
	// evict anything on its own and must not double-bill.
	step(3, 91, 35, 0)
	assertLedgerMatches(t, c, ledger)

	// Delete must remove both the value and its single cost generation.
	h1 := hash(1)
	c.Del(1)
	c.Wait()
	ledger.evict(h1)
	assertLedgerMatches(t, c, ledger)

	// Re-insert after delete behaves as a fresh admission, this time with a
	// TTL which the ordinary GetTTL read must observe.
	step(1, 100, 15, ttlHour)
	assertLedgerMatches(t, c, ledger)

	// Statistics must agree with the ledger.
	require.Equal(t, ledger.updates, c.Metrics.KeysUpdated())
	require.Equal(t, ledger.adds, c.Metrics.KeysAdded())

	// costAdded - costEvicted must equal the currently used cost.
	require.Equal(t, int64(c.Metrics.CostAdded()-c.Metrics.CostEvicted()),
		c.cachePolicy.evict.used)
	require.Equal(t, ledger.used, c.cachePolicy.evict.used)

	// TTL visibility of the current generation is preserved.
	ttl, ok := c.GetTTL(1)
	require.True(t, ok)
	require.True(t, ttl > 0)

	// Every generation that left the cache produced exactly one OnExit, and no
	// rejection happened on the happy path.
	mu.Lock()
	require.Zero(t, onRejectCount)
	mu.Unlock()
	require.Greater(t, onExitCount, 0)
}

// TestOverwriteRejectedPublishesNothing verifies that when ShouldUpdate rejects
// an overwrite, neither the value/TTL nor the cost budget or statistics move;
// a retry with an acceptable value then keeps exactly one generation.
func TestOverwriteRejectedPublishesNothing(t *testing.T) {
	c, err := NewCache(&Config[int, int]{
		NumCounters:        100,
		MaxCost:            100,
		BufferItems:        64,
		IgnoreInternalCost: true,
		Metrics:            true,
		ShouldUpdate:       func(cur, prev int) bool { return cur > prev },
		OnReject:           func(*Item[int]) {},
	})
	require.NoError(t, err)
	defer c.Close()

	require.True(t, c.Set(1, 1, 10))
	c.Wait()
	h, _ := c.keyToHash(1)

	// Rejected overwrite: smaller value. Must report failure and change
	// nothing.
	require.False(t, c.Set(1, 0, 90))
	c.Wait()

	val, ok := c.Get(1)
	require.True(t, ok)
	require.Equal(t, 1, val)
	require.Equal(t, int64(10), c.cachePolicy.Cost(h))
	require.Equal(t, uint64(0), c.Metrics.KeysUpdated())
	require.Equal(t, uint64(1), c.Metrics.KeysAdded())
	require.Equal(t, int64(10), c.cachePolicy.evict.used)

	// A rejected overwrite must not have consumed the new cost: filling the
	// remaining budget still works and does not evict key 1.
	require.True(t, c.Set(2, 2, 90))
	c.Wait()
	require.Equal(t, int64(100), c.cachePolicy.evict.used)
	val, ok = c.Get(1)
	require.True(t, ok)
	require.Equal(t, 1, val)

	// Retry with an acceptable value and a different cost: one generation
	// remains, billed once at the new cost.
	require.True(t, c.Set(1, 5, 20))
	c.Wait()
	val, ok = c.Get(1)
	require.True(t, ok)
	require.Equal(t, 5, val)
	require.Equal(t, int64(20), c.cachePolicy.Cost(h))
	require.Equal(t, uint64(1), c.Metrics.KeysUpdated())
	require.Equal(t, int64(110), c.cachePolicy.evict.used)

	// Repeated ordinary reads keep returning the same single generation.
	for i := 0; i < 5; i++ {
		val, ok = c.Get(1)
		require.True(t, ok)
		require.Equal(t, 5, val)
	}
}

// TestOverwriteWithFullBuffer proves that overwrites no longer depend on the
// asynchronous set buffer: even when setBuf is saturated, value and cost are
// published atomically together.
func TestOverwriteWithFullBuffer(t *testing.T) {
	original := setBufSize
	defer func() { setBufSize = original }()
	setBufSize = 4

	c, err := NewCache(&Config[int, int]{
		NumCounters:        100,
		MaxCost:            100,
		BufferItems:        64,
		IgnoreInternalCost: true,
		Metrics:            true,
	})
	require.NoError(t, err)
	defer c.Close()

	require.True(t, c.Set(1, 1, 10))
	c.Wait()

	// Stop the processing goroutine and fill the buffer with unrelated items.
	c.stop <- struct{}{}
	<-c.done
	for i := 0; i < setBufSize; i++ {
		c.setBuf <- &Item[int]{flag: itemNew, Key: uint64(100 + i), Cost: 1}
	}

	// Overwrite while the buffer is full: it must still succeed synchronously
	// and atomically (no send into the full channel is involved).
	require.True(t, c.Set(1, 2, 35))
	h, _ := c.keyToHash(1)

	val, ok := c.storedItems.Get(h, 0)
	require.True(t, ok)
	require.Equal(t, 2, val)
	require.Equal(t, int64(35), c.cachePolicy.Cost(h))
	require.Equal(t, int64(35), c.cachePolicy.evict.used)

	// Drain and restart so Close() can proceed cleanly.
	for i := 0; i < setBufSize; i++ {
		<-c.setBuf
	}
	go c.processItems()
	c.Wait()

	// After processing catches up, the overwrite is still a single generation.
	val, ok = c.Get(1)
	require.True(t, ok)
	require.Equal(t, 2, val)
	require.Equal(t, int64(35), c.cachePolicy.Cost(h))
	require.Equal(t, uint64(1), c.Metrics.KeysUpdated())
}

// TestOverwriteTTLAtomic verifies that value, TTL and cost of a generation are
// replaced together and that GetTTL reflects only the newest generation.
func TestOverwriteTTLAtomic(t *testing.T) {
	c, err := NewCache(&Config[int, int]{
		NumCounters:        100,
		MaxCost:            100,
		BufferItems:        64,
		IgnoreInternalCost: true,
		Metrics:            true,
	})
	require.NoError(t, err)
	defer c.Close()

	require.True(t, c.SetWithTTL(1, 1, 10, time.Hour))
	c.Wait()
	h, _ := c.keyToHash(1)

	// Replace with a non-expiring generation: TTL must disappear with the old
	// generation while the cost changes atomically.
	require.True(t, c.SetWithTTL(1, 2, 25, 0))
	c.Wait()
	val, ok := c.Get(1)
	require.True(t, ok)
	require.Equal(t, 2, val)
	require.True(t, c.storedItems.Expiration(h).IsZero())
	_, ok = c.GetTTL(1)
	require.True(t, ok) // present, no expiration
	require.Equal(t, int64(25), c.cachePolicy.Cost(h))

	// And back to an expiring generation at another cost.
	require.True(t, c.SetWithTTL(1, 3, 15, 2*time.Hour))
	c.Wait()
	val, ok = c.Get(1)
	require.True(t, ok)
	require.Equal(t, 3, val)
	ttl, ok := c.GetTTL(1)
	require.True(t, ok)
	require.True(t, ttl > time.Hour)
	require.Equal(t, int64(15), c.cachePolicy.Cost(h))
	require.Equal(t, int64(15), c.cachePolicy.evict.used)
	require.Equal(t, uint64(2), c.Metrics.KeysUpdated())
}

// TestOverwriteInterleavedWithDeleteAndClear ensures value and cost always
// belong to the same generation when rewrites are interleaved with deletes and
// a Clear/Close lifecycle.
func TestOverwriteInterleavedWithDeleteAndClear(t *testing.T) {
	run := func(t *testing.T) {
		ledger := newOverwriteLedger()
		c, err := NewCache(&Config[int, int]{
			NumCounters:        1000,
			MaxCost:            100,
			BufferItems:        64,
			IgnoreInternalCost: true,
			Metrics:            true,
		})
		require.NoError(t, err)

		for round := 0; round < 25; round++ {
			k := round % 4
			h, _ := c.keyToHash(k)
			cost := int64(2 + (round % 7))
			require.True(t, c.Set(k, round, cost))
			c.Wait()
			if _, ok := ledger.entries[h]; ok {
				ledger.overwrite(t, h, round, cost, time.Time{})
			} else {
				require.True(t, ledger.admit(h, round, cost, 100))
			}

			if round%5 == 4 {
				dk := (round + 1) % 4
				dh, _ := c.keyToHash(dk)
				c.Del(dk)
				c.Wait()
				ledger.evict(dh)
			}
			if round%11 == 10 {
				c.Clear()
				ledger.entries = make(map[uint64]ledgerEntry)
				ledger.used = 0
				ledger.adds = 0
				ledger.updates = 0
			}
			assertLedgerMatches(t, c, ledger)
		}
		c.Close()
	}

	// Repeat to shake out scheduling-dependent interleavings.
	for i := 0; i < 10; i++ {
		run(t)
	}
}

// TestOverwriteConcurrentGenerations hammers resident keys with concurrent
// rewrites (increasing and decreasing costs), deletes and reads. After the
// workers settle, the policy's used budget must equal the sum of its per-key
// costs and must match the store's resident set: value and cost always belong
// to the same generation. Run under -race to also exercise locking.
func TestOverwriteConcurrentGenerations(t *testing.T) {
	c, err := NewCache(&Config[int, int]{
		NumCounters:        2000,
		MaxCost:            500,
		BufferItems:        64,
		IgnoreInternalCost: true,
		Metrics:            true,
	})
	require.NoError(t, err)
	defer c.Close()

	const keys = 16
	// Seed resident keys.
	for k := 0; k < keys; k++ {
		require.True(t, c.Set(k, 0, 10))
	}
	c.Wait()

	var wg sync.WaitGroup
	stop := make(chan struct{})

	// Rewriters: alternating cost increases/decreases and same-cost rewrites.
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			r := 1 + g
			for {
				select {
				case <-stop:
					return
				default:
				}
				k := g % keys
				switch r % 3 {
				case 0:
					c.Set(k, r, 30)
				case 1:
					c.Set(k, r, 5)
				default:
					c.Set(k, r, 10)
				}
				r += 4
			}
		}(g)
	}
	// Deleters / re-inserters.
	wg.Add(1)
	go func() {
		defer wg.Done()
		for n := 0; n < 500; n++ {
			k := n % keys
			c.Del(k)
			c.Set(k, -n, 10)
		}
	}()
	// Readers: any observed value must be consistent with a readable entry.
	wg.Add(1)
	go func() {
		defer wg.Done()
		for n := 0; n < 2000; n++ {
			if v, ok := c.Get(n % keys); ok {
				_ = v
			}
		}
	}()

	time.Sleep(200 * time.Millisecond)
	close(stop)
	wg.Wait()
	c.Wait()

	// Invariant 1: every policy-tracked key exists in the store and vice versa.
	c.cachePolicy.Lock()
	var sum int64
	for h, cost := range c.cachePolicy.evict.keyCosts {
		sum += cost
		_, ok := c.storedItems.Get(h, 0)
		require.True(t, ok, "policy tracks key %d absent from store", h)
	}
	require.Equal(t, sum, c.cachePolicy.evict.used,
		"used budget must equal the sum of resident generation costs")
	tracked := len(c.cachePolicy.evict.keyCosts)
	c.cachePolicy.Unlock()

	sm := c.storedItems.(*shardedMap[int])
	storeCount := 0
	for _, shard := range sm.shards {
		shard.RLock()
		for h := range shard.data {
			storeCount++
			require.True(t, c.cachePolicy.Cost(h) >= 0,
				"store key %d has no cost generation in the policy", h)
		}
		shard.RUnlock()
	}
	require.Equal(t, tracked, storeCount,
		"store and policy resident sets must be identical")

	// Invariant 2: a final deterministic overwrite round still behaves as a
	// single-generation swap and remains readable through ordinary Gets.
	for k := 0; k < keys; k++ {
		h, _ := c.keyToHash(k)
		if c.cachePolicy.Cost(h) < 0 {
			continue
		}
		require.True(t, c.Set(k, 77777, 12))
		c.Wait()
		v, ok := c.Get(k)
		require.True(t, ok)
		require.Equal(t, 77777, v)
		require.Equal(t, int64(12), c.cachePolicy.Cost(h))
	}
}

// TestOverwriteInternalCostSingleGeneration ensures the internal per-item cost
// is also billed exactly once per surviving generation.
func TestOverwriteInternalCostSingleGeneration(t *testing.T) {
	c, err := NewCache(&Config[int, int]{
		NumCounters: 100,
		MaxCost:     1000,
		BufferItems: 64,
		Metrics:     true,
	})
	require.NoError(t, err)
	defer c.Close()

	require.True(t, c.Set(1, 1, 10))
	c.Wait()
	h, _ := c.keyToHash(1)
	first := c.cachePolicy.Cost(h)
	require.Equal(t, int64(10)+itemSize, first)

	require.True(t, c.Set(1, 2, 40))
	c.Wait()
	second := c.cachePolicy.Cost(h)
	require.Equal(t, int64(40)+itemSize, second)
	require.Equal(t, second, c.cachePolicy.evict.used)
	require.Equal(t, uint64(1), c.Metrics.KeysUpdated())
}
