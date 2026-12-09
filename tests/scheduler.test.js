const { test } = require('node:test');
const assert = require('node:assert/strict');
const { findOpenSlots, eventAppliesOnDate, expandEventsForDate } = require('../scheduler.js');
const date = '2026-12-10';
const event = (start, end, day = date) => ({ title: 'Busy', date: day, start, end });
const sample = [event('13:00', '14:15'), event('15:00', '16:00')];
const find = (events, duration = 45) => findOpenSlots(events, date, duration, '13:00', '17:00');
test('requested example and exact event boundaries', () => {
  assert.deepEqual(find(sample), [{ start: '14:15', end: '15:00' }, { start: '16:00', end: '16:45' }]);
  assert.deepEqual(find(sample, 75), []);
});
test('empty day and other dates', () => {
  assert.deepEqual(find([]), [{ start: '13:00', end: '13:45' }]);
  assert.deepEqual(find([event('13:00', '17:00', '2026-12-11')]), find([]));
  assert.deepEqual(find([], 240), [{ start: '13:00', end: '17:00' }]);
  assert.deepEqual(find([], 241), []);
});
test('unsorted overlapping, nested, and touching events merge without mutating input', () => {
  const events = [event('14:00', '15:00'), event('12:00', '14:15'), event('13:15', '13:30'), event('15:00', '16:00')];
  const before = JSON.stringify(events);
  assert.deepEqual(find(events), [{ start: '16:00', end: '16:45' }]);
  assert.equal(JSON.stringify(events), before);
});
test('window clipping and outside events', () => {
  assert.deepEqual(find([event('12:00', '18:00')]), []);
  assert.deepEqual(find([event('10:00', '13:00'), event('17:00', '18:00')]), find([]));
  assert.deepEqual(find([event('14:00', '18:00')]), [{ start: '13:00', end: '13:45' }]);
});
test('invalid duration and window', () => {
  for (const duration of [0, -1, 1.5, NaN]) assert.throws(() => find([], duration), RangeError);
  for (const latest of ['12:00', '13:00', '25:00', '']) {
    assert.throws(() => findOpenSlots([], date, 45, '13:00', latest), RangeError);
  }
});
test('recurring events and workday preference expansion', () => {
  const work = { title: 'Work', date: '2026-12-09', start: '09:00', end: '17:00', recurrence: 'weekdays' };
  assert.equal(eventAppliesOnDate(work, '2026-12-11'), true); // Friday
  assert.equal(eventAppliesOnDate(work, '2026-12-12'), false); // Saturday
  const expanded = expandEventsForDate([], '2026-12-10', { work_enabled: true, work_start: '09:00', work_end: '17:00', work_days: [1, 2, 3, 4, 5] });
  assert.equal(expanded.length, 1);
  assert.equal(expanded[0].start, '09:00');
});
