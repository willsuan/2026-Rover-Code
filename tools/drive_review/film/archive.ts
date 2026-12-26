export function binary(data: string) {
  const text = atob(data),
    bytes = new Uint8Array(text.length);
  for (let i = 0; i < bytes.length; i++) bytes[i] = text.charCodeAt(i);
  return bytes;
}
export async function unpackBytes() {
  const el = document.getElementById("bundle")!;
  const bytes = binary(el.textContent!.trim());
  el.textContent = "";
  const data = new Blob([bytes.buffer])
    .stream()
    .pipeThrough(new DecompressionStream("gzip"));
  const raw = await new Response(data).arrayBuffer();
  const sum = Array.from(
    new Uint8Array(await crypto.subtle.digest("SHA-256", raw)),
    (n) => n.toString(16).padStart(2, "0"),
  ).join("");
  if (sum !== el.dataset.hash) throw Error("Scene digest changed");
  return { raw, sum };
}
