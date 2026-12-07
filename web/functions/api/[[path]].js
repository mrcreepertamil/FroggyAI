const BACKEND = "https://froggyai.pratheepraj263.workers.dev";

export async function onRequest(context) {
  const incoming = new URL(context.request.url);
  const target = new URL(incoming.pathname + incoming.search, BACKEND);
  const headers = new Headers(context.request.headers);
  headers.delete("host");
  headers.set("x-forwarded-host", incoming.host);

  const init = {
    method: context.request.method,
    headers,
    redirect: "manual"
  };

  if (context.request.method !== "GET" && context.request.method !== "HEAD") {
    init.body = context.request.body;
  }

  return fetch(new Request(target, init));
}
