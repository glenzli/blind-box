const styles = `
[data-mb-component="train-gallery"][data-mb-status="ready"] {
  background: transparent;
  border: 0;
  border-radius: 0;
  margin: 20px 0 30px;
  overflow: visible;
}
[data-mb-component="train-gallery"][data-mb-status="ready"] > .component-tools {
  display: none;
}
.prose .train-gallery {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: clamp(10px, 2.2vw, 20px);
  list-style: none;
  margin: 0;
  padding: 0;
}
.train-gallery > li {
  display: flex;
  min-width: 0;
  padding: 0;
  margin: 0;
}
.prose .train-gallery-card {
  width: 100%;
  min-width: 0;
  box-sizing: border-box;
  display: grid;
  grid-template-rows: auto 1fr;
  border: 1px solid var(--line);
  border-radius: 12px;
  background: var(--paper);
  color: var(--text);
  overflow: hidden;
  text-decoration: none;
}
.prose .train-gallery-card img {
  width: 100%;
  height: auto;
  display: block;
  aspect-ratio: 3 / 2;
  object-fit: cover;
  object-position: var(--train-framing, center);
  border-radius: 0;
  background: var(--soft);
}
.train-gallery-card strong {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 6px;
  padding: 9px clamp(9px, 1.7vw, 16px);
  min-height: 30px;
  font-size: clamp(0.82rem, 1.65vw, 1.03rem);
  font-weight: 620;
  line-height: 1.35;
}
.train-gallery-card strong::after {
  content: "";
  width: 5px;
  height: 5px;
  flex: none;
  margin: 0.48em 3px 0 0;
  border-top: 1.5px solid currentColor;
  border-right: 1.5px solid currentColor;
  transform: rotate(45deg);
  color: var(--muted);
}
.train-gallery-card:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 3px;
}
@media (hover: hover) {
  .prose .train-gallery-card:hover {
    border-color: var(--muted);
    background: var(--soft);
  }
}
`;

// Keep the subject in frame where a wide photograph needs a tighter crop.
const framing = new Map([
  ["102", "84% center"],
  ["110", "right center"],
]);

export function mount({ element }) {
  const source = element.parentElement?.querySelector(":scope > table");
  const links = source?.querySelectorAll("a[href]");
  if (!links?.length)
    throw new Error("The gallery requires linked photographs.");

  const gallery = document.createElement("ul");
  gallery.className = "train-gallery";
  gallery.setAttribute("role", "list");

  for (const original of links) {
    const image = original.querySelector("img");
    const title = original.querySelector("strong");
    if (!image || !title)
      throw new Error("A train card needs a picture and title.");

    const item = document.createElement("li");
    // Keep the reader's rewritten link and its native keyboard navigation.
    const card = original.cloneNode(false);
    card.className = "train-gallery-card";
    const photo = image.cloneNode(true);
    photo.loading = "lazy";
    photo.decoding = "async";
    const number = card
      .getAttribute("href")
      .match(/#user-content-train-(\d{3})$/)?.[1];
    const position = framing.get(number);
    if (position) photo.style.setProperty("--train-framing", position);

    card.append(photo, title.cloneNode(true));
    item.append(card);
    gallery.append(item);
  }

  const style = document.createElement("style");
  style.textContent = styles;
  element.append(style, gallery);
  return () => {
    style.remove();
    gallery.remove();
  };
}
