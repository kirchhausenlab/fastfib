import { spawn } from "node:child_process";
import { createServer } from "node:net";
import { dirname, resolve } from "node:path";
import { createInterface } from "node:readline/promises";
import { fileURLToPath } from "node:url";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const monorepoRoot = resolve(scriptDir, "../../..");
const webDir = resolve(monorepoRoot, "apps/web");
const backendHost = process.env.FASTFIB_DEV_API_HOST ?? "127.0.0.1";
const backendPortRaw = process.env.FASTFIB_DEV_API_PORT ?? "8000";
const hasPinnedBackendPort = process.env.FASTFIB_DEV_API_PORT != null;
const explicitBackendTarget = process.env.FASTFIB_DEV_API_TARGET ?? null;
let isShuttingDown = false;

function startProcess(command, args, cwd, envExtras = {}) {
  const child = spawn(command, args, {
    stdio: "inherit",
    cwd,
    env: {
      ...process.env,
      ...envExtras,
    },
  });
  return child;
}

let backend;
let frontend;

const ACCESS_ENV = "FASTFIB_DEV_ACCESS";

/**
 * Who may open this development FastFIB: "local" (this computer) or "network" (every computer that
 * can reach this one). FASTFIB_DEV_ACCESS answers in advance; otherwise a terminal is asked, and
 * anything without a terminal (scripts, tests) stays local.
 */
async function chooseAccess() {
  const preset = (process.env[ACCESS_ENV] ?? "").trim().toLowerCase();
  if (preset === "local" || preset === "network") return preset;
  if (preset !== "") {
    throw new Error(`Invalid ${ACCESS_ENV}: ${process.env[ACCESS_ENV]} (use "local" or "network").`);
  }
  if (!process.stdin.isTTY || !process.stdout.isTTY) return "local";

  console.log(
    [
      "",
      "Who may open this FastFIB?",
      "  1) This computer only (default)",
      "  2) Other computers on the network too",
      "     There is no password: anyone who can reach this computer can read, write",
      "     and delete your files through FastFIB.",
      `(Set ${ACCESS_ENV}=local or ${ACCESS_ENV}=network to skip this question.)`,
    ].join("\n"),
  );
  const prompt = createInterface({ input: process.stdin, output: process.stdout });
  try {
    for (;;) {
      const answer = (await prompt.question("Choice [1]: ")).trim().toLowerCase();
      if (answer === "" || answer === "1" || answer === "local") return "local";
      if (answer === "2" || answer === "network") return "network";
      console.log("Type 1 or 2.");
    }
  } finally {
    prompt.close();
  }
}

async function isPortAvailable(host, port) {
  return await new Promise((resolvePromise) => {
    const server = createServer();
    server.once("error", () => resolvePromise(false));
    server.once("listening", () => {
      server.close(() => resolvePromise(true));
    });
    server.listen(port, host);
  });
}

function parsePort(text) {
  const parsed = Number.parseInt(String(text), 10);
  if (!Number.isInteger(parsed) || parsed < 1 || parsed > 65535) {
    throw new Error(`Invalid FASTFIB_DEV_API_PORT: ${text}`);
  }
  return parsed;
}

async function chooseBackendPort(host, preferredPort, hasPinnedPort) {
  if (hasPinnedPort) return preferredPort;
  const maxOffset = 100;
  for (let offset = 0; offset <= maxOffset; offset += 1) {
    const candidate = preferredPort + offset;
    if (candidate > 65535) break;
    // Probe for an available local port to avoid startup failures on common defaults.
    // A tiny race remains between probing and bind, but this removes most conflicts.
    // If a race still occurs, process monitoring below will fail fast.
    if (await isPortAvailable(host, candidate)) {
      return candidate;
    }
  }
  throw new Error(
    `No available backend port found in range ${preferredPort}-${Math.min(preferredPort + maxOffset, 65535)}.`,
  );
}

function shutdown(exitCode = 0) {
  if (isShuttingDown) return;
  isShuttingDown = true;
  process.exitCode = exitCode;
  if (backend && !backend.killed) backend.kill("SIGINT");
  if (frontend && !frontend.killed) frontend.kill("SIGINT");
}

function watchProcess(name, child) {
  child.on("error", (error) => {
    console.error(`[dev] ${name} failed to start:`, error);
    shutdown(1);
  });
  child.on("exit", (code, signal) => {
    if (isShuttingDown) return;
    const exitCode = code ?? 1;
    const reason = signal ? `signal ${signal}` : `code ${exitCode}`;
    console.error(`[dev] ${name} exited (${reason}). Stopping dev environment.`);
    shutdown(exitCode === 0 ? 1 : exitCode);
  });
}

async function main() {
  const access = await chooseAccess();
  console.log(
    access === "network"
      ? "[dev] Open to the network: other computers can open this FastFIB."
      : "[dev] Open to this computer only.",
  );
  const preferredBackendPort = parsePort(backendPortRaw);
  const selectedBackendPort = await chooseBackendPort(backendHost, preferredBackendPort, hasPinnedBackendPort);
  if (!hasPinnedBackendPort && selectedBackendPort !== preferredBackendPort) {
    console.warn(
      `[dev] Port ${preferredBackendPort} is in use; using ${selectedBackendPort}. ` +
        "Set FASTFIB_DEV_API_PORT to pin a specific backend port.",
    );
  }

  const backendTarget = explicitBackendTarget ?? `http://${backendHost}:${selectedBackendPort}`;
  console.log(`[dev] API target: ${backendTarget}`);

  // The root uv project, whose environment also runs the FastFIB stages.
  backend = startProcess(
    "uv",
    ["run", "fastfib-server", "--host", backendHost, "--port", String(selectedBackendPort), "--reload"],
    monorepoRoot,
  );
  // Vite serves the page and forwards /api to the backend, which itself stays on this computer.
  frontend = startProcess("npm", ["run", "dev:ui"], webDir, {
    FASTFIB_DEV_API_TARGET: backendTarget,
    [ACCESS_ENV]: access,
  });

  watchProcess("backend", backend);
  watchProcess("frontend", frontend);
}

main().catch((error) => {
  console.error("[dev] Failed to start development environment:", error);
  process.exit(1);
});

process.on("SIGINT", () => shutdown(0));
process.on("SIGTERM", () => shutdown(0));
