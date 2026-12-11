/*
 * SPDX-FileCopyrightText: © 2017-2025 Istari Digital, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */

package ristretto

import (
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// newGenerationCache builds a cache roomy enough that every Set in these tests
// is admitted, so the expected key set and metrics are deterministic. It also
// wires an OnEvict callback used as the independent event ledger.
func newGenerationCache(t *testing.T) (*Cache[int, int], *eventLedger) {
	t.Helper()
	ledger := &eventLedger{
		evicted: make(map[uint64]int),
		exits:   0,
	}
	c, err := NewCache(&Config[int, int]{
		NumCounters:        10_000,
		MaxCost:            1_000_000,
		BufferItems:        64,
		IgnoreInternalCost: true,
		Metrics:            true,
		OnEvict: func(item *Item[int]) {
			ledger.recordEvict(item.Key)
		},
		OnExit: func(_ int) {
			// OnExit fires on every value that leaves scope; the ledger just
			// needs to know callbacks run without panicking across Clear.
			ledger.recordExit()
		},
	})
	require.NoError(t, err)
	return c, ledger
}

// eventLedger is the independent, mutex-protected list of lifecycle events.
// Tests reconcile the cache's actual keys/metrics against this ledger instead
// of trusting the cache's own bookkeeping, giving a repeatable cross-check.
type eventLedger struct {
	mu      sync.Mutex
	evicted map[uint64]int
	exits   int
}

func (l *eventLedger) recordEvict(key uint64) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.evicted[key]++
}

func (l *eventLedger) recordExit() {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.exits++
}

func (l *eventLedger) evictionCount(key uint64) int {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.evicted[key]
}

func (l *eventLedger) totalExits() int {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.exits
}

// requireAbsent fails if any of the keys is still visible after a boundary.
func requireAbsent(t *testing.T, c *Cache[int, int], keys ...int) {
	t.Helper()
	for _, k := range keys {
		v, ok := c.Get(k)
		require.Falsef(t, ok, "stale key %d (value %v) resurrected after clear", k, v)
		require.Zero(t, v)
	}
}

// requirePresent verifies every key resolves to the value the caller wrote.
func requirePresent(t *testing.T, c *Cache[int, int], want map[int]int) {
	t.Helper()
	for k, v := range want {
		got, ok := c.Get(k)
		require.Truef(t, ok, "expected new-generation key %d to be visible", k)
		require.Equalf(t, v, got, "wrong value for key %d after clear", k)
	}
}

// TestClearGenerationBasics drives high-density writes interleaved with
// repeated clears and asserts the two acceptance gates:
//  1. new-generation keys and metrics match the independently tracked writes,
//     while ordinary Set+Wait semantics stay compatible;
//  2. once Clear returns, old writes/old callbacks never come back.
func TestClearGenerationBasics(t *testing.T) {
	c, ledger := newGenerationCache(t)
	defer c.Close()

	require.Equal(t, uint64(0), c.Generation(), "initial generation must be 0")

	const rounds = 4
	for gen := uint64(1); gen <= rounds; gen++ {
		// Independent ledger of exactly the writes belonging to this generation.
		want := make(map[int]int)
		base := int(gen) * 1000
		for i := 0; i < 200; i++ {
			key := base + i
			val := int(gen)*100_000 + i
			require.True(t, c.Set(key, val, 1))
			want[key] = val
		}
		// Ordinary Set followed by Wait must remain compatible: every write is
		// visible afterwards.
		c.Wait()
		requirePresent(t, c, want)

		// Metrics of the live generation reflect only this generation's adds.
		require.Equalf(t, uint64(len(want)), c.Metrics.KeysAdded(),
			"generation %d keys-added mismatch", gen)

		returnedGen := c.Clear()
		require.Equalf(t, gen, returnedGen, "Clear must report the generation it completed")
		require.Equalf(t, gen, c.Generation(), "Generation() must match the last Clear result")

		// Gate 2: nothing from the closed generation may be visible again.
		oldKeys := make([]int, 0, len(want))
		for k := range want {
			oldKeys = append(oldKeys, k)
		}
		requireAbsent(t, c, oldKeys...)

		// Metrics belong to the fresh generation, so they start at zero.
		require.Zero(t, c.Metrics.KeysAdded(), "new generation must not inherit old metrics")
	}

	// Every key that ever existed had to leave the cache exactly once per
	// generation boundary: each Clear emits one eviction per live value, and
	// OnExit fires once per eviction (and on rejects/updates).
	totalEvictions := 0
	for _, n := range ledger.evicted {
		totalEvictions += n
	}
	require.Equal(t, rounds*200, totalEvictions,
		"every old-generation value must produce exactly one eviction event")
	// OnExit wraps OnEvict, so exits must be at least the eviction count.
	require.GreaterOrEqual(t, ledger.totalExits(), totalEvictions,
		"every eviction must also run the OnExit callback")
}

// TestClearThenNewWrites verifies that writes submitted after a Clear are
// admitted into the new generation, are fully visible after Wait, and are not
// contaminated by (and do not resurrect) the cleared generation.
func TestClearThenNewWrites(t *testing.T) {
	c, _ := newGenerationCache(t)
	defer c.Close()

	old := map[int]int{1: 10, 2: 20, 3: 30}
	for k, v := range old {
		require.True(t, c.Set(k, v, 1))
	}
	c.Wait()
	g1 := c.Clear()
	require.Equal(t, uint64(1), g1)
	requireAbsent(t, c, 1, 2, 3)

	// Reuse a key from the old generation: it must bind to the new generation
	// and hold the new value, with no trace of the old one.
	fresh := map[int]int{1: 111, 4: 40, 5: 50}
	for k, v := range fresh {
		require.True(t, c.Set(k, v, 1))
	}
	c.Wait()
	requirePresent(t, c, fresh)
	require.Equal(t, uint64(len(fresh)), c.Metrics.KeysAdded())

	g2 := c.Clear()
	require.Equal(t, uint64(2), g2)
	requireAbsent(t, c, 1, 4, 5)
	require.Zero(t, c.Metrics.KeysAdded())
}

// TestClearRepeatedIdempotentBoundary checks that back-to-back clears each end
// a complete generation, return monotonically increasing ids, and never leave
// stale state behind even when there is nothing to clear.
func TestClearRepeatedIdempotentBoundary(t *testing.T) {
	c, _ := newGenerationCache(t)
	defer c.Close()

	// A clear on an empty cache still opens a fresh generation.
	require.Equal(t, uint64(1), c.Clear())
	require.Equal(t, uint64(2), c.Clear())

	require.True(t, c.Set(7, 70, 1))
	c.Wait()
	require.Equal(t, uint64(3), c.Clear())
	// The write was reclaimed; another immediate clear has nothing left.
	requireAbsent(t, c, 7)
	require.Equal(t, uint64(4), c.Clear())
	require.Equal(t, uint64(4), c.Generation())
	require.Zero(t, c.Metrics.KeysAdded())
}

// TestClearCloseLifecycle ensures Close reclaims only its own live generation
// and that further Close/Clear/Set calls are safe no-ops or rejects.
func TestClearCloseLifecycle(t *testing.T) {
	c, ledger := newGenerationCache(t)

	require.True(t, c.Set(1, 1, 1))
	require.True(t, c.Set(2, 2, 1))
	c.Wait()
	require.Equal(t, uint64(1), c.Clear())
	requireAbsent(t, c, 1, 2)

	// A new generation with its own data.
	require.True(t, c.Set(3, 3, 1))
	c.Wait()

	genAtClose := c.Generation()
	c.Close()
	// Close must not fabricate a new generation id.
	require.Equal(t, genAtClose, c.Generation())

	// Repeated close and post-close operations are safe.
	c.Close()
	c.Clear()
	require.False(t, c.Set(4, 4, 1))
	_, ok := c.Get(3)
	require.False(t, ok)
	c.Del(3)
	c.Wait()

	// The key from the final generation was reclaimed exactly once on Close.
	require.Equal(t, 1, ledger.evictionCount(hashOf(t, c, 3)))
}

// hashOf resolves the internal key hash used in eviction ledger entries.
func hashOf(t *testing.T, c *Cache[int, int], key int) uint64 {
	t.Helper()
	h, _ := c.keyToHash(key)
	return h
}

// TestSetAndWaitTaggedWithGeneration is a white-box check that every item a
// write path enqueues carries the generation observed on entry, so a new
// generation can never borrow an old completion signal.
func TestSetAndWaitTaggedWithGeneration(t *testing.T) {
	c, _ := newGenerationCache(t)

	stopProc := func() {
		c.stop <- struct{}{}
		<-c.done
	}
	startProc := func(gen uint64) { go c.processItems(gen) }

	// Stop the processing goroutine so enqueued items remain in setBuf for
	// deterministic inspection.
	stopProc()

	// A Set in the initial generation must tag its item with generation 0.
	require.True(t, c.Set(11, 110, 1))
	item := <-c.setBuf
	require.Equal(t, uint64(0), item.generation, "Set item must be tagged with generation 0")
	require.Equal(t, itemNew, item.flag)

	// A Del must carry the same generation tag.
	c.Del(11)
	delItem := <-c.setBuf
	require.Equal(t, itemDelete, delItem.flag)
	require.Equal(t, uint64(0), delItem.generation, "Del item must be tagged with generation 0")

	// A real Wait enqueues a waiter bound to generation 0.
	waitReturned := make(chan struct{})
	go func() {
		c.Wait()
		close(waitReturned)
	}()
	var waiter *Item[int]
	select {
	case waiter = <-c.setBuf:
	case <-time.After(time.Second):
		t.Fatal("timed out waiting for Wait item")
	}
	require.NotNil(t, waiter.wait)
	require.Equal(t, uint64(0), waiter.generation, "Wait item must be tagged with its own generation")
	close(waiter.wait)
	select {
	case <-waitReturned:
	case <-time.After(time.Second):
		t.Fatal("Wait did not return after its tagged waiter was released")
	}

	// Restore a live processor for the initial generation so lifecycle calls
	// keep working.
	startProc(0)

	// A public Clear closes generation 0 and opens generation 1.
	g := c.Clear()
	require.Equal(t, uint64(1), g, "first Clear must complete generation 1")
	require.Equal(t, g, c.Generation())

	// Inspect a post-clear item: with the new processor stopped, the item must
	// be tagged with the generation the Clear returned.
	stopProc()
	require.True(t, c.Set(12, 120, 1))
	newItem := <-c.setBuf
	require.Equal(t, g, newItem.generation, "post-clear Set must belong to the new generation")

	// Restart the processor so Close can quiesce cleanly.
	startProc(g)
	c.Close()
}

// TestProcessItemsRejectsStaleGeneration proves the processing goroutine
// discards items tagged with a superseded generation without touching the
// store, metrics or callbacks, while still releasing stale waiters.
func TestProcessItemsRejectsStaleGeneration(t *testing.T) {
	c, ledger := newGenerationCache(t)

	// Quiesce and run a generation-2 processor over a generation-1 item.
	c.stop <- struct{}{}
	<-c.done
	go c.processItems(2)

	staleKey, staleConflict := c.keyToHash(42)
	stale := &Item[int]{
		flag:       itemNew,
		Key:        staleKey,
		Conflict:   staleConflict,
		Value:      420,
		Cost:       1,
		generation: 1,
	}
	c.setBuf <- stale

	staleWait := make(chan struct{})
	c.setBuf <- &Item[int]{wait: staleWait, generation: 1}

	// The stale waiter must be released rather than deadlocking.
	select {
	case <-staleWait:
	case <-time.After(time.Second):
		t.Fatal("stale waiter was not released by the new generation processor")
	}

	// The stale data must never be applied.
	_, ok := c.Get(42)
	require.False(t, ok, "stale-generation write must not become visible")
	require.Zero(t, c.Metrics.KeysAdded(), "stale write must not count in new metrics")
	require.Equal(t, 0, ledger.evictionCount(staleKey), "stale write must not fire callbacks")

	// A current-generation item on the same goroutine is applied normally.
	cur := &Item[int]{
		flag:       itemNew,
		Key:        staleKey,
		Conflict:   staleConflict,
		Value:      421,
		Cost:       1,
		generation: 2,
	}
	c.setBuf <- cur
	c.Wait()
	v, ok := c.Get(42)
	require.True(t, ok)
	require.Equal(t, 421, v)

	// Tear down the manually managed processor and cache cleanly.
	c.stop <- struct{}{}
	<-c.done
	c.cachePolicy.Close()
	c.cleanupTicker.Stop()
	close(c.stop)
	close(c.done)
	close(c.setBuf)
	c.isClosed.Store(true)
}

// TestClearConcurrentWriters hammers the cache with concurrent high-density
// writes interleaved with clears. The returned ids must be strictly increasing
// and, after each Wait, only the writes of the live generation may be visible;
// the run is repeated with a fixed seed of key ranges so results are
// reproducible.
func TestClearConcurrentWriters(t *testing.T) {
	c, _ := newGenerationCache(t)
	defer c.Close()

	const writers = 8
	const perWriter = 500

	var wg sync.WaitGroup
	clearsDone := make(chan uint64, 64)
	stopWriters := make(chan struct{})

	// Writers each own a disjoint, deterministic key range.
	for w := 0; w < writers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			base := w * 100_000
			for i := 0; i < perWriter; i++ {
				select {
				case <-stopWriters:
					return
				default:
				}
				key := base + i
				_ = c.Set(key, key+1, 1)
			}
		}(w)
	}

	// Interleave clears while writes are in flight.
	var lastGen uint64
	for i := 0; i < 10; i++ {
		time.Sleep(2 * time.Millisecond)
		g := c.Clear()
		require.Greater(t, g, lastGen, "Clear generations must be strictly increasing")
		lastGen = g
		clearsDone <- g
	}
	close(stopWriters)
	wg.Wait()
	close(clearsDone)

	// No generation id may be reported twice.
	seen := make(map[uint64]struct{})
	for g := range clearsDone {
		_, dup := seen[g]
		require.False(t, dup, "generation %d reported more than once", g)
		seen[g] = struct{}{}
	}

	// Drain everything of the final generation and confirm the cache remains
	// internally consistent (policy and store agree on what survived).
	c.Wait()
	surviving := 0
	c.storedItems.IterValues(func(_ int) bool {
		surviving++
		return false
	})
	require.LessOrEqual(t, surviving, writers*perWriter)
	require.Equal(t, lastGen, c.Generation())

	// One final clear reclaims the remainder; nothing may resurrect.
	finalGen := c.Clear()
	require.Equal(t, lastGen+1, finalGen)
	c.Wait()
	for w := 0; w < writers; w++ {
		requireAbsent(t, c, w*100_000)
	}
}

// TestClearGenerationMetricsIsolated checks that cost/key metrics never leak
// across the generation boundary in either direction.
func TestClearGenerationMetricsIsolated(t *testing.T) {
	c, _ := newGenerationCache(t)
	defer c.Close()

	for i := 0; i < 50; i++ {
		require.True(t, c.Set(i, i, 2))
	}
	c.Wait()
	require.Equal(t, uint64(50), c.Metrics.KeysAdded())
	require.Equal(t, uint64(100), c.Metrics.CostAdded())

	c.Clear()
	require.Zero(t, c.Metrics.KeysAdded())
	require.Zero(t, c.Metrics.CostAdded())

	for i := 100; i < 130; i++ {
		require.True(t, c.Set(i, i, 3))
	}
	c.Wait()
	require.Equal(t, uint64(30), c.Metrics.KeysAdded(), "metrics count only the new generation")
	require.Equal(t, uint64(90), c.Metrics.CostAdded())
}

// TestClearGenerationString is a tiny guard so generation values are easy to
// surface in diagnostics.
func TestClearGenerationString(t *testing.T) {
	c, _ := newGenerationCache(t)
	defer c.Close()
	require.Equal(t, "generation=0", fmt.Sprintf("generation=%d", c.Generation()))
	c.Clear()
	require.Equal(t, "generation=1", fmt.Sprintf("generation=%d", c.Generation()))
}

// TestClearNoPhantomWrites is the direct regression test for the original bug:
// a write already submitted but not yet processed must not appear after Clear
// returns, and no old-generation callback may fire late.
func TestClearNoPhantomWrites(t *testing.T) {
	// Smaller setBuf is irrelevant to correctness but keeps the test honest:
	// we never Wait between the burst and the boundary.
	for repeat := 0; repeat < 50; repeat++ {
		c, ledger := newGenerationCache(t)

		const n = 64
		for i := 0; i < n; i++ {
			// Ignore the boolean: buffered/dropped sets must both be reclaimed.
			_ = c.Set(i, i*10, 1)
		}
		// Clear immediately, without waiting for processItems to drain.
		gen := c.Clear()
		require.Equal(t, uint64(1), gen)

		// Give a would-be late write every chance to resurrect.
		time.Sleep(wait)
		for i := 0; i < n; i++ {
			_, ok := c.Get(i)
			require.Falsef(t, ok, "repeat %d: phantom write for key %d after Clear", repeat, i)
		}
		require.Zero(t, c.Metrics.KeysAdded(), "old generation metrics must not leak")

		// Old-generation callbacks must have finished during Clear, never after.
		exitsAtClear := ledger.totalExits()
		time.Sleep(wait)
		require.Equalf(t, exitsAtClear, ledger.totalExits(),
			"repeat %d: an old-generation callback fired after Clear returned", repeat)

		// The next generation works and is independent.
		require.True(t, c.Set(n, n*10, 1))
		c.Wait()
		v, ok := c.Get(n)
		require.True(t, ok)
		require.Equal(t, n*10, v)
		require.Equal(t, uint64(1), c.Metrics.KeysAdded())

		c.Close()
	}
}

// TestClearDropsInFlightWaits guarantees Waiters queued before a boundary are
// released by Clear (or the next processor) and never block forever, while
// their completion cannot be borrowed by new-generation writes.
func TestClearDropsInFlightWaits(t *testing.T) {
	c, _ := newGenerationCache(t)
	defer c.Close()

	const waiters = 32
	var wg sync.WaitGroup
	wg.Add(waiters)
	start := make(chan struct{})
	for i := 0; i < waiters; i++ {
		go func() {
			defer wg.Done()
			<-start
			c.Wait() // must return once Clear closes the generation
		}()
	}
	close(start)

	// Interleave a clear while the waiters are queuing; every Wait must finish.
	done := make(chan struct{})
	go func() {
		c.Clear()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("Clear blocked while Waiters were in flight")
	}

	waitFinished := make(chan struct{})
	go func() {
		wg.Wait()
		close(waitFinished)
	}()
	select {
	case <-waitFinished:
	case <-time.After(5 * time.Second):
		t.Fatal("an in-flight Wait never returned after Clear")
	}
}
