# Nextcloud MCP on CasaOS (personal deployment)

Lives on `deploy/casaos` only. Two ways to run it:

| | Tailnet only | Public, for claude.ai |
|---|---|---|
| Mode | single-user (`docker-compose.casaos.yml` as is) | `login_flow` (OAuth) |
| Who can call it | anything on the tailnet | only users who log in with Nextcloud |
| Reaches it | Claude Code / Desktop on your devices | claude.ai connector, mobile app |

The single-user mode has **no authentication**: never put it behind a public
proxy. Going public means switching to `login_flow` first.

## Tailnet only

Import `docker-compose.casaos.yml` in CasaOS (App Store → Custom Install →
Import), set `NEXTCLOUD_USERNAME` and an app password in `NEXTCLOUD_PASSWORD`.
The endpoint is `http://server.tail11bfd5.ts.net:8765/mcp`:

```bash
claude mcp add --transport http nextcloud http://server.tail11bfd5.ts.net:8765/mcp
```

## Public, for claude.ai

claude.ai connectors authenticate with OAuth only. A Nginx Proxy Manager
Access List or Basic Auth in front of `/mcp` blocks them, so the protection
has to be the MCP server's own OAuth (`login_flow`), with Nextcloud as the
identity provider.

### 1. Nextcloud: OpenID Connect provider

Your Nextcloud does not have it yet (`/.well-known/openid-configuration`
answers 404).

1. Apps → install **OpenID Connect provider** (`oidc`).
2. Administration settings → OpenID Connect provider → Add client:
   - Redirect URI: `https://mcp.<your-domain>/oauth/callback`
   - Flow: authorization code, type **confidential**
   - Resource identifier: `https://mcp.<your-domain>/mcp`
   - Scopes: empty (all)
3. Keep the client ID and secret for step 3. Use a static client: the `oidc`
   app deletes dynamically registered ones after about an hour.

### 2. Nginx Proxy Manager: proxy host

- Domain: `mcp.<your-domain>`, scheme `http`, forward to `192.168.1.2`, port `8765`.
- Websockets Support: on. Block Common Exploits: on.
- SSL: Let's Encrypt certificate, Force SSL, HTTP/2.
- **No Access List.**
- Advanced, so long streamed responses are not buffered or cut. Leave out
  `proxy_http_version`: Websockets Support already sets it, and nginx rejects
  the duplicate (the host shows Offline):

  ```nginx
  proxy_buffering off;
  proxy_cache off;
  proxy_read_timeout 3600s;
  proxy_send_timeout 3600s;
  ```

Nextcloud itself must also be reachable over HTTPS on its public domain, since
the browser is sent there to log in.

### 3. Container environment

Edit the app in CasaOS and replace the environment with:

```yaml
NEXTCLOUD_HOST: http://192.168.1.2:10081          # data leg, internal
NEXTCLOUD_PUBLIC_ISSUER_URL: https://<your-nextcloud-domain>
NEXTCLOUD_MCP_SERVER_URL: https://mcp.<your-domain>
MCP_DEPLOYMENT_MODE: login_flow
NEXTCLOUD_OIDC_CLIENT_ID: <client id from step 1>
NEXTCLOUD_OIDC_CLIENT_SECRET: <client secret from step 1>
TOKEN_STORAGE_DB: /app/data/tokens.db
TOKEN_ENCRYPTION_KEY: <generated, see below>
CIMD_ALLOWED_HOSTS: claude.ai                     # lets claude.ai register itself
```

Remove `NEXTCLOUD_USERNAME` and `NEXTCLOUD_PASSWORD`: each user gets their own
app password through Login Flow v2 the first time they connect.

`CIMD_ALLOWED_HOSTS` matters: the server advertises no registration endpoint,
so claude.ai identifies itself with a Client ID Metadata Document hosted on
`claude.ai`. Without the variable, adding the connector fails.

Generate the encryption key (a Fernet key: 32 random bytes, URL-safe base64)
once and keep it. Changing it loses the stored app passwords:

```bash
openssl rand -base64 32 | tr '+/' '-_'
```

### 4. claude.ai

Settings → Connectors → Add custom connector, URL `https://mcp.<your-domain>/mcp`.
The first use opens a Nextcloud login, then a Login Flow v2 approval page.

See `docs/login-flow-v2.md` for the full mode and its troubleshooting.
