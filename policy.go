/*
 * SPDX-FileCopyrightText: © 2017-2025 Istari Digital, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */

package ristretto

import (
	"math"
	"sync"
	"sync/atomic"

	"github.com/dgraph-io/ristretto/v2/z"
)

const (
	// lfuSample is the number of items to sample when looking at eviction
	// candidates. 5 seems to be the most optimal number [citation needed].
	lfuSample = 5
)

func newPolicy[V any](numCounters, maxCost int64) *defaultPolicy[V] {
	return newDefaultPolicy[V](numCounters, maxCost)
}

type defaultPolicy[V any] struct {
	sync.Mutex
	admit    *tinyLFU
	evict    *sampledLFU
	itemsCh  chan []uint64
	stop     chan struct{}
	done     chan struct{}
	isClosed bool
	metrics  *Metrics
}

func newDefaultPolicy[V any](numCounters, maxCost int64) *defaultPolicy[V] {
	p := &defaultPolicy[V]{
		admit:   newTinyLFU(numCounters),
		evict:   newSampledLFU(maxCost, numCounters),
		itemsCh: make(chan []uint64, 3),
		stop:    make(chan struct{}),
		done:    make(chan struct{}),
	}
	go p.processItems()
	return p
}

func (p *defaultPolicy[V]) CollectMetrics(metrics *Metrics) {
	p.metrics = metrics
	p.evict.metrics = metrics
}

type policyPair struct {
	key  uint64
	cost int64
}

func (p *defaultPolicy[V]) processItems() {
	for {
		select {
		case items := <-p.itemsCh:
			p.Lock()
			p.admit.Push(items)
			p.Unlock()
		case <-p.stop:
			p.done <- struct{}{}
			return
		}
	}
}

func (p *defaultPolicy[V]) Push(keys []uint64) bool {
	if p.isClosed {
		return false
	}

	if len(keys) == 0 {
		return true
	}

	select {
	case p.itemsCh <- keys:
		p.metrics.add(keepGets, keys[0], uint64(len(keys)))
		return true
	default:
		p.metrics.add(dropGets, keys[0], uint64(len(keys)))
		return false
	}
}

// Add decides whether the item with the given key and cost should be accepted by
// the policy. It returns the list of victims that have been evicted and a boolean
// indicating whether the incoming item should be accepted.
//
// Add preserves the historical two-result signature for compatibility. Hard
// capacity/domain rejections (cost over MaxCost, negative cost) are reported as
// (nil, false); callers that need the stable rejection cause should use
// AddWithError.
func (p *defaultPolicy[V]) Add(key uint64, cost int64) ([]*Item[V], bool) {
	victims, added, _ := p.admitRequest(key, cost)
	return victims, added
}

// AddWithError is the error-returning admission entry point. It has the same
// admission and eviction semantics as Add, but a hard capacity/domain rejection
// returns the stable sentinel ErrCostExceedsMaxCost or ErrInvalidCost (use
// errors.Is) instead of a bare false.
//
// When err is non-nil the call is atomic: the cost guard runs before any map,
// counter, sketch/sample or metric mutation, so existing items and counters
// are untouched and no eviction victim is produced. The caller may correct the
// cost and call again.
func (p *defaultPolicy[V]) AddWithError(key uint64, cost int64) ([]*Item[V], bool, error) {
	return p.admitRequest(key, cost)
}

// admitRequest is the single admission decision core. It takes p.Lock itself,
// so Add and AddWithError are safe to call without an external lock.
func (p *defaultPolicy[V]) admitRequest(key uint64, cost int64) (victims []*Item[V], added bool, err error) {
	p.Lock()
	defer p.Unlock()

	maxCost := p.evict.getMaxCost()

	// Costs are non-negative resource quantities. Reject negative values
	// (which can only arise from arithmetic wrap or a caller bug) before they
	// can decrease the cumulative ledger.
	if cost < 0 {
		return nil, false, ErrInvalidCost
	}

	// Cannot add an item bigger than entire cache. This is an exact
	// comparison on the int64 domain and never depends on cumulative sums, so
	// a budget close to MaxInt64 cannot bypass it through overflow.
	if cost > maxCost {
		return nil, false, ErrCostExceedsMaxCost
	}

	// No need to go any further if the item is already in the cache.
	if has := p.evict.updateIfHas(key, cost); has {
		// An update does not count as an addition, so return false.
		return nil, false, nil
	}

	// If the execution reaches this point, the key doesn't exist in the cache.
	// The ledger invariant is that used is the exact (non-wrapping) sum of the
	// resident non-negative costs and, for a normally configured cache,
	// 0 <= used <= maxCost. The free room is therefore a plain subtraction that
	// cannot overflow; the fit test below replaces the old
	// maxCost-(used+cost) expression whose intermediate sum could wrap at the
	// int64 boundary.
	if cost <= p.evict.roomAvailable() {
		// There's enough room in the cache to store the new item without
		// overflowing. Do that now and stop here.
		p.evict.add(key, cost)
		p.metrics.add(costAdd, key, uint64(cost))
		return nil, true, nil
	}

	// incHits is the hit count for the incoming item.
	incHits := p.admit.Estimate(key)
	// sample is the eviction candidate pool to be filled via random sampling.
	// TODO: perhaps we should use a min heap here. Right now our time
	// complexity is N for finding the min. Min heap should bring it down to
	// O(lg N).
	sample := make([]*policyPair, 0, lfuSample)
	// As items are evicted they will be appended to victims.
	victims = make([]*Item[V], 0)

	// Delete victims until there's enough space or a minKey is found that has
	// more hits than incoming item. The room predicate is recomputed from the
	// exact ledger after every deletion.
	for cost > p.evict.roomAvailable() {
		// Fill up empty slots in sample.
		sample = p.evict.fillSample(sample)

		// Find minimally used item in sample.
		minKey, minHits, minId, minCost := uint64(0), int64(math.MaxInt64), 0, int64(0)
		for i, pair := range sample {
			// Look up hit count for sample key.
			if hits := p.admit.Estimate(pair.key); hits < minHits {
				minKey, minHits, minId, minCost = pair.key, hits, i, pair.cost
			}
		}

		// If the incoming item isn't worth keeping in the policy, reject.
		if incHits < minHits {
			p.metrics.add(rejectSets, key, 1)
			return victims, false, nil
		}

		// Delete the victim from metadata.
		p.evict.del(minKey)

		// Delete the victim from sample.
		sample[minId] = sample[len(sample)-1]
		sample = sample[:len(sample)-1]
		// Store victim in evicted victims slice.
		victims = append(victims, &Item[V]{
			Key:      minKey,
			Conflict: 0,
			Cost:     minCost,
		})
	}

	p.evict.add(key, cost)
	p.metrics.add(costAdd, key, uint64(cost))
	return victims, true, nil
}

func (p *defaultPolicy[V]) Has(key uint64) bool {
	p.Lock()
	_, exists := p.evict.keyCosts[key]
	p.Unlock()
	return exists
}

func (p *defaultPolicy[V]) Del(key uint64) {
	p.Lock()
	p.evict.del(key)
	p.Unlock()
}

func (p *defaultPolicy[V]) Cap() int64 {
	p.Lock()
	capacity := p.evict.roomAvailable()
	p.Unlock()
	return capacity
}

func (p *defaultPolicy[V]) Update(key uint64, cost int64) {
	p.Lock()
	p.evict.updateIfHas(key, cost)
	p.Unlock()
}

func (p *defaultPolicy[V]) Cost(key uint64) int64 {
	p.Lock()
	if cost, found := p.evict.keyCosts[key]; found {
		p.Unlock()
		return cost
	}
	p.Unlock()
	return -1
}

func (p *defaultPolicy[V]) Clear() {
	p.Lock()
	p.admit.clear()
	p.evict.clear()
	p.Unlock()
}

func (p *defaultPolicy[V]) Close() {
	if p.isClosed {
		return
	}

	// Block until the p.processItems goroutine returns.
	p.stop <- struct{}{}
	<-p.done
	close(p.stop)
	close(p.done)
	close(p.itemsCh)
	p.isClosed = true
}

func (p *defaultPolicy[V]) MaxCost() int64 {
	if p == nil || p.evict == nil {
		return 0
	}
	return p.evict.getMaxCost()
}

func (p *defaultPolicy[V]) UpdateMaxCost(maxCost int64) {
	if p == nil || p.evict == nil {
		return
	}
	p.evict.updateMaxCost(maxCost)
}

// sampledLFU is an eviction helper storing key-cost pairs.
type sampledLFU struct {
	// NOTE: align maxCost to 64-bit boundary for use with atomic.
	// As per https://golang.org/pkg/sync/atomic/: "On ARM, x86-32,
	// and 32-bit MIPS, it is the caller’s responsibility to arrange
	// for 64-bit alignment of 64-bit words accessed atomically.
	// The first word in a variable or in an allocated struct, array,
	// or slice can be relied upon to be 64-bit aligned."
	maxCost  int64
	used     int64
	keyCap   int64
	metrics  *Metrics
	keyCosts map[uint64]int64
}

func newSampledLFU(maxCost, numCounters int64) *sampledLFU {
	// Pre-allocate keyCosts assuming the recommended 10:1 counter-to-item ratio
	// to minimize map resizing.
	capacity := numCounters / 10
	return &sampledLFU{
		keyCosts: make(map[uint64]int64, capacity),
		maxCost:  maxCost,
		keyCap:   capacity,
	}
}

func (p *sampledLFU) getMaxCost() int64 {
	return atomic.LoadInt64(&p.maxCost)
}

func (p *sampledLFU) updateMaxCost(maxCost int64) {
	atomic.StoreInt64(&p.maxCost, maxCost)
}

// roomAvailable returns maxCost-used, the cost budget currently free. The
// admission path keeps both values in the non-negative int64 domain and
// maintains used as the exact sum of keyCosts, so this subtraction is exact
// for every supported configuration. The checked helper additionally makes an
// out-of-domain UpdateMaxCost value wrap-free: overflow is reported as the
// saturated boundary rather than silently rolling over.
func (p *sampledLFU) roomAvailable() int64 {
	room, ok := checkedSubInt64(p.getMaxCost(), p.used)
	if !ok {
		if p.getMaxCost() < 0 {
			return math.MinInt64
		}
		return math.MaxInt64
	}
	return room
}

// roomLeft returns the room remaining for an item of the given cost. It is
// overflow-safe; production admission uses roomAvailable plus an explicit
// cost comparison instead, while this helper remains for callers and tests
// that want the combined value.
func (p *sampledLFU) roomLeft(cost int64) int64 {
	room := p.roomAvailable()
	left, ok := checkedSubInt64(room, cost)
	if !ok {
		// The true result is below MinInt64: report a large deficit rather
		// than a wrapped, possibly positive value.
		return math.MinInt64
	}
	return left
}

func (p *sampledLFU) fillSample(in []*policyPair) []*policyPair {
	if len(in) >= lfuSample {
		return in
	}
	for key, cost := range p.keyCosts {
		in = append(in, &policyPair{key, cost})
		if len(in) >= lfuSample {
			return in
		}
	}
	return in
}

func (p *sampledLFU) del(key uint64) {
	cost, ok := p.keyCosts[key]
	if !ok {
		return
	}
	// used is the exact sum including this key's cost (all stored costs are
	// non-negative), so the subtraction cannot underflow. The checked update
	// is defense in depth against any pre-existing saturated ledger state.
	if used, ok := checkedSubInt64(p.used, cost); ok {
		p.used = used
	} else {
		p.used = 0
	}
	delete(p.keyCosts, key)
	p.metrics.add(costEvict, key, uint64(cost))
	p.metrics.add(keyEvict, key, 1)
}

func (p *sampledLFU) add(key uint64, cost int64) {
	p.keyCosts[key] = cost
	// Callers only add after proving cost <= roomAvailable, which keeps the
	// new total within maxCost <= MaxInt64. The checked accumulation keeps
	// the ledger wrap-free even for direct/internal callers.
	if used, ok := checkedAddInt64(p.used, cost); ok {
		p.used = used
	} else {
		p.used = math.MaxInt64
	}
}

func (p *sampledLFU) updateIfHas(key uint64, cost int64) bool {
	if prev, found := p.keyCosts[key]; found {
		// Update the cost of an existing key, but don't worry about evicting.
		// Evictions will be handled the next time a new item is added.
		p.metrics.add(keyUpdate, key, 1)
		if prev > cost {
			diff := prev - cost
			p.metrics.add(costAdd, key, ^(uint64(diff) - 1))
		} else if cost > prev {
			diff := cost - prev
			p.metrics.add(costAdd, key, uint64(diff))
		}
		// Replace prev by cost in the cumulative ledger using checked
		// arithmetic so a boundary-spanning rewrite can never wrap used into a
		// negative or tiny value. The per-key map always keeps the exact
		// cost; in the impossible-to-represent out-of-int64 total regime the
		// cumulative field saturates at the boundary.
		rest, ok := checkedSubInt64(p.used, prev)
		if ok {
			if updated, ok := checkedAddInt64(rest, cost); ok {
				p.used = updated
			} else {
				p.used = math.MaxInt64
			}
		} else {
			p.used = math.MaxInt64
		}
		p.keyCosts[key] = cost
		return true
	}
	return false
}

func (p *sampledLFU) clear() {
	p.used = 0
	p.keyCosts = make(map[uint64]int64, p.keyCap)
}

// tinyLFU is an admission helper that keeps track of access frequency using
// tiny (4-bit) counters in the form of a count-min sketch.
// tinyLFU is NOT thread safe.
type tinyLFU struct {
	freq    *cmSketch
	door    *z.Bloom
	incrs   int64
	resetAt int64
}

func newTinyLFU(numCounters int64) *tinyLFU {
	return &tinyLFU{
		freq:    newCmSketch(numCounters),
		door:    z.NewBloomFilter(float64(numCounters), 0.01),
		resetAt: numCounters,
	}
}

func (p *tinyLFU) Push(keys []uint64) {
	for _, key := range keys {
		p.Increment(key)
	}
}

func (p *tinyLFU) Estimate(key uint64) int64 {
	hits := p.freq.Estimate(key)
	if p.door.Has(key) {
		hits++
	}
	return hits
}

func (p *tinyLFU) Increment(key uint64) {
	// Flip doorkeeper bit if not already done.
	if added := p.door.AddIfNotHas(key); !added {
		// Increment count-min counter if doorkeeper bit is already set.
		p.freq.Increment(key)
	}
	p.incrs++
	if p.incrs >= p.resetAt {
		p.reset()
	}
}

func (p *tinyLFU) reset() {
	// Zero out incrs.
	p.incrs = 0
	// clears doorkeeper bits
	p.door.Clear()
	// halves count-min counters
	p.freq.Reset()
}

func (p *tinyLFU) clear() {
	p.incrs = 0
	p.door.Clear()
	p.freq.Clear()
}
