// Pure scheduling functions: no DOM, storage, or changes to the input events.
// Times are same-day HH:MM strings; findOpenSlots returns one earliest start per free gap.
function findOpenSlots(events, date, duration, earliest, latest) {
  const minutes = time => {
    if (typeof time !== "string" || !/^([01]\d|2[0-3]):[0-5]\d$/.test(time)) return NaN;
    const [hours, mins] = time.split(":").map(Number);
    return hours * 60 + mins;
  };
  const clock = value => `${String(Math.floor(value / 60)).padStart(2, "0")}:${String(value % 60).padStart(2, "0")}`;
  const start = minutes(earliest);
  const finish = minutes(latest);
  if (!Number.isInteger(duration) || duration <= 0) {
    throw new RangeError("Enter a positive whole number of minutes.");
  }
  if (!Number.isFinite(start) || !Number.isFinite(finish) || finish <= start) {
    throw new RangeError("Latest finish must be after earliest start on the same day.");
  }
  const expanded = expandEventsForDate(events, date);
  const busy = expanded
    .map(event => [minutes(event.start), minutes(event.end)])
    .filter(([from, to]) => Number.isFinite(from) && Number.isFinite(to) && to > from && to > start && from < finish)
    .map(([from, to]) => [Math.max(start, from), Math.min(finish, to)])
    .sort((a, b) => a[0] - b[0]);
  const slots = [];
  let cursor = start;
  for (const [from, to] of busy) {
    if (from - cursor >= duration) slots.push({ start: clock(cursor), end: clock(cursor + duration) });
    // Advancing only forwards merges overlapping, nested, and touching periods.
    cursor = Math.max(cursor, to);
  }
  if (finish - cursor >= duration) slots.push({ start: clock(cursor), end: clock(cursor + duration) });
  return slots;
}

function isoWeekday(dateStr) {
  const day = new Date(`${dateStr}T12:00:00`).getDay();
  return day === 0 ? 7 : day;
}

function eventAppliesOnDate(event, dateStr) {
  const rec = (event.recurrence || "none").toLowerCase();
  if (!event.date) return false;
  if (rec === "none") return event.date === dateStr;
  if (dateStr < event.date) return false;
  if (event.recurrence_end && dateStr > event.recurrence_end) return false;
  const iso = isoWeekday(dateStr);
  if (rec === "daily") return true;
  if (rec === "weekdays") return iso <= 5;
  if (rec === "weekends") return iso >= 6;
  if (rec === "weekly") return iso === isoWeekday(event.date);
  return false;
}

function expandEventsForDate(events, dateStr, preferences) {
  const list = events.filter(event => eventAppliesOnDate(event, dateStr));
  if (preferences && preferences.work_enabled) {
    const workDays = Array.isArray(preferences.work_days) ? preferences.work_days : [1, 2, 3, 4, 5];
    const ws = preferences.work_start || "09:00";
    const we = preferences.work_end || "17:00";
    if (workDays.includes(isoWeekday(dateStr)) && ws < we) {
      const alreadyHasWork = list.some(e => e.start === ws && e.end === we && /work/i.test(e.title));
      if (!alreadyHasWork) {
        list.push({
          id: `routine-work-${dateStr}`,
          title: "Workday",
          date: dateStr,
          start: ws,
          end: we,
          category: "work",
          recurrence: "weekdays",
          synthetic: true,
          completed: false,
        });
      }
    }
  }
  return list;
}

if (typeof module !== "undefined") {
  module.exports = { findOpenSlots, eventAppliesOnDate, expandEventsForDate };
}
