const form = document.querySelector("#event-form");
const status = document.querySelector("#status");

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const fields = new FormData(form);
  const title = String(fields.get("title")).trim();

  if (!title) {
    status.textContent = "Enter an event title.";
    return;
  }

  if (fields.get("end") <= fields.get("start")) {
    status.textContent = "End time must be after start time.";
    return;
  }

  // First milestone: create an event item and add it to #events.
  status.textContent = `Form works. The event title is "${title}".`;
});
