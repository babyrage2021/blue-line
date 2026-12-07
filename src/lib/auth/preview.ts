/**
 * Shared LIVE-PREVIEW OAuth client (server-only — NEVER import from the client).
 *
 * The sandbox serves each live preview on a dynamic `https://*.grok-sandbox.com`
 * URL, which can't be pre-registered per app. The broker instead exposes ONE
 * shared "preview" client that accepts any
 * `https://*.grok-sandbox.com/api/auth/oauth2/callback/*`
 * (broker: `app-builder-deployer/auth/src/preview-oauth.ts`). When deployed, the
 * deployer injects a per-app `GROK_AUTH_*` that overrides the preview client
 * (see `server.ts`).
 *
 * The client id is a public preview name. The client secret is never stored in
 * this repo: set `GROK_PREVIEW_CLIENT_SECRET` (or `GROK_AUTH_CLIENT_SECRET`) in
 * the environment. With auth off, an empty secret leaves the broker unused.
 */
export const PREVIEW_CLIENT_ID = "grok_preview";

function readPreviewClientSecret(): string {
  const fromPreview = process.env.GROK_PREVIEW_CLIENT_SECRET?.trim();
  if (fromPreview) return fromPreview;
  const fromAuth = process.env.GROK_AUTH_CLIENT_SECRET?.trim();
  return fromAuth || "";
}

export const PREVIEW_CLIENT_SECRET = readPreviewClientSecret();

/** The shared auth broker issuer (OIDC discovery lives under it). */
export const GROK_ISSUER_DEFAULT = "https://auth.grok.me";

/**
 * Host patterns whose callbacks the preview client accepts. Better Auth derives
 * the live preview's real origin from the request host and validates it against
 * this list (wildcard-matched), so the OAuth `redirect_uri` becomes the concrete
 * `https://<preview-host>/api/auth/oauth2/callback/...` the broker allows.
 */
export const PREVIEW_ALLOWED_HOSTS = ["*.grok-sandbox.com"] as const;
