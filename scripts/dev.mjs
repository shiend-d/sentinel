import { spawn } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const runPython = path.join(root, "scripts", "run-python.mjs");
const nextBin = path.join(root, "node_modules", "next", "dist", "bin", "next");
const isWindows = process.platform === "win32";

const children = [];
let shuttingDown = false;

function killTree(child) {
  if (!child?.pid || child.killed) return;
  if (isWindows) {
    spawn("taskkill", ["/pid", String(child.pid), "/T", "/F"], { stdio: "ignore" });
    return;
  }
  try {
    process.kill(-child.pid, "SIGTERM");
  } catch {
    child.kill("SIGTERM");
  }
}

function shutdown(code = 0) {
  if (shuttingDown) return;
  shuttingDown = true;
  children.forEach(killTree);
  setTimeout(() => process.exit(code), 400);
}

process.on("SIGINT", () => shutdown(0));
process.on("SIGTERM", () => shutdown(0));

function start(name, command, args, options) {
  const child = spawn(command, args, {
    cwd: root,
    stdio: "inherit",
    detached: !isWindows,
    ...options,
  });
  children.push(child);
  child.on("exit", (code) => {
    if (!shuttingDown) {
      console.error(`${name} berhenti (kode ${code ?? "?"}).`);
      shutdown(code ?? 1);
    }
  });
  child.on("error", (error) => {
    console.error(`${name} gagal start: ${error.message}`);
    shutdown(1);
  });
}

start(
  "backend",
  process.execPath,
  [runPython, "-m", "uvicorn", "app.main:app", "--reload", "--port", "8000"],
);
start("frontend", process.execPath, [nextBin, "dev"]);
