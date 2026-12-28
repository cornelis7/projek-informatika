export default {
  async fetch(request, env) {
    if (request.method !== "POST") {
      return new Response("cuaca-telegram-relay ok", { status: 200 });
    }

    const secret = request.headers.get("X-Telegram-Bot-Api-Secret-Token") || "";
    if (env.TG_SECRET && secret !== env.TG_SECRET) {
      return new Response("forbidden", { status: 403 });
    }

    let update;
    try {
      update = await request.json();
    } catch {
      return new Response("bad request", { status: 400 });
    }

    if (!update || typeof update !== "object") {
      return new Response("ok", { status: 200 });
    }

    const repo = env.GH_REPO || "cornelis7/projek-informatika";
    const r = await fetch(`https://api.github.com/repos/${repo}/dispatches`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.GH_PAT}`,
        Accept: "application/vnd.github+json",
        "Content-Type": "application/json",
        "User-Agent": "cuaca-telegram-relay",
      },
      body: JSON.stringify({ event_type: "telegram", client_payload: { update } }),
    });

    if (!r.ok) {
      const teks = await r.text();
      return new Response("github error: " + teks, { status: 502 });
    }
    return new Response("ok", { status: 200 });
  },
};
