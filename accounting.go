/*
 * SPDX-FileCopyrightText: © 2017-2025 Istari Digital, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */

package ristretto

import (
	"errors"
	"math"
)

// Stable, sentinel errors for capacity accounting. Callers should detect the
// cause of a failed write with errors.Is instead of matching on error text.
var (
	// ErrCostExceedsMaxCost is returned when an item cannot be admitted because
	// its cost is greater than the cache capacity (Config.MaxCost /
	// Cache.MaxCost), or because adding the internally accounted cost would
	// overflow the int64 cost domain.
	//
	// A call that fails with this error is atomic with respect to the cache:
	// no key is inserted, no resident cost or counter changes, no metrics are
	// updated and no eviction/rejection callback is invoked. The caller can
	// correct the cost (or raise MaxCost) and retry; the retry follows the
	// normal admission path.
	ErrCostExceedsMaxCost = errors.New("ristretto: item cost exceeds MaxCost")

	// ErrInvalidCost is returned for costs outside the supported accounting
	// domain (a negative cost). Costs represent non-negative resource
	// consumption, and a negative value would corrupt the cumulative ledger.
	ErrInvalidCost = errors.New("ristretto: item cost must be non-negative")

	// ErrCacheUnavailable is returned by the synchronous admission entry
	// points when the cache is nil, closed, or a concurrent Clear has reclaimed
	// the generation the write was queued into.
	ErrCacheUnavailable = errors.New("ristretto: cache is unavailable")
)

// Common alternative spellings of the over-limit sentinel. They are aliases of
// ErrCostExceedsMaxCost so errors.Is matches any of them.
var (
	ErrMaxCostExceeded     = ErrCostExceedsMaxCost
	ErrCostTooLarge        = ErrCostExceedsMaxCost
	ErrCostExceedsCapacity = ErrCostExceedsMaxCost
)

// admissionOutcome is the result delivered by processItems to a synchronous
// admission call that attached an Item.admitReply channel.
type admissionOutcome struct {
	// admitted is true when the item was accepted into the cache (or an
	// existing key's cost was updated). It is false when the TinyLFU policy
	// declined the item; err is non-nil only for a hard capacity/domain
	// rejection that performed no accounting change.
	admitted bool
	err      error
}

// checkedAddInt64 returns a+b and ok=false when the signed addition overflows
// int64. On overflow the returned value is the saturated boundary.
func checkedAddInt64(a, b int64) (int64, bool) {
	if b > 0 && a > math.MaxInt64-b {
		return math.MaxInt64, false
	}
	if b < 0 && a < math.MinInt64-b {
		return math.MinInt64, false
	}
	return a + b, true
}

// checkedSubInt64 returns a-b and ok=false when the signed subtraction
// overflows int64. On overflow the returned value is the saturated boundary.
func checkedSubInt64(a, b int64) (int64, bool) {
	if b > 0 && a < math.MinInt64+b {
		return math.MinInt64, false
	}
	if b < 0 && a > math.MaxInt64+b {
		return math.MaxInt64, false
	}
	return a - b, true
}

// SetWithError is the synchronous, error-returning counterpart of Set. Like
// Set it evaluates Config.Cost when cost is 0 and adds the internal storage
// cost unless Config.IgnoreInternalCost is set, and it applies the same
// admission, eviction and callback pipeline as Set.
//
// Unlike Set (whose bool only reports whether the write was buffered),
// SetWithError blocks until the write has been processed and returns the
// stable ErrCostExceedsMaxCost sentinel (detect it with errors.Is) when the
// item is over capacity or its cost cannot be accounted without overflow. In
// that case the call has no effect on existing items, costs, metrics or
// callbacks and the caller may retry with a corrected cost. A nil error means
// the write was fully processed; the item may still have been declined by the
// TinyLFU admission policy (observe it via Get or use SetChecked for the
// admitted flag).
func (c *Cache[K, V]) SetWithError(key K, value V, cost int64) error {
	_, err := c.setAdmissionSync(key, value, cost)
	return err
}

// SetChecked works like SetWithError and additionally reports whether the
// item was admitted by the policy. A non-nil error always denotes a hard
// capacity/domain rejection with no state change; admitted is then false.
func (c *Cache[K, V]) SetChecked(key K, value V, cost int64) (bool, error) {
	return c.setAdmissionSync(key, value, cost)
}

// setAdmissionSync enqueues an item carrying a reply channel and waits for the
// processItems goroutine to finish applying it (including evictions and
// callbacks). All ordering and cost evaluation rules are identical to Set.
func (c *Cache[K, V]) setAdmissionSync(key K, value V, cost int64) (bool, error) {
	if c == nil {
		return false, ErrCacheUnavailable
	}
	if c.isClosed.Load() {
		return false, ErrCacheUnavailable
	}

	keyHash, conflictHash := c.keyToHash(key)
	reply := make(chan admissionOutcome, 1)
	i := &Item[V]{
		flag:       itemNew,
		Key:        keyHash,
		Conflict:   conflictHash,
		Value:      value,
		Cost:       cost,
		admitReply: reply,
	}

	// Mirror SetWithTTL: an existing key is updated in the central map eagerly
	// (the queued item then takes the itemUpdate path, which only refreshes
	// the policy cost). For a new key this Update is a no-op.
	if prev, ok := c.storedItems.Update(i); ok {
		c.onExit(prev)
		i.flag = itemUpdate
	}

	// Blocking send: setBuf has a large buffer and the processItems goroutine
	// always drains it while the cache is live. The recover guards the narrow
	// shutdown race in which Close has already closed setBuf.
	if !c.sendSetBuf(i) {
		return false, ErrCacheUnavailable
	}

	outcome := <-reply
	return outcome.admitted, outcome.err
}

// sendSetBuf enqueues an item and reports false if the buffer has been closed
// by Cache.Close. A send on a closed channel panics, so the panic is contained
// here and translated into ErrCacheUnavailable by the caller.
func (c *Cache[K, V]) sendSetBuf(i *Item[V]) (sent bool) {
	defer func() {
		if recover() != nil {
			sent = false
		}
	}()
	c.setBuf <- i
	return true
}
