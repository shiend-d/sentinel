import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const backend = path.join(root, "backend");
const isWindows = process.platform === "win32";
const isNixOS = process.platform === "linux" && existsSync("/nix/store");

let command;
let args;
let cwd;

if (isNixOS) {
  // NixOS needs the wrapper that sets LD_LIBRARY_PATH for manylinux wheels.
  command = "bash";
  args = [path.join(root, "scripts", "nix-python.sh"), ...process.argv.slice(2)];
  cwd = root;
} else {
  const python = isWindows
    ? path.join(backend, ".venv", "Scripts", "python.exe")
    : path.join(backend, ".venv", "bin", "python");

  if (!existsSync(python)) {
    console.error(`Python venv tidak ditemukan: ${python}`);
    if (isWindows) {
      console.error("Windows:");
      console.error("  py -3.12 -m venv backend\\.venv");
      console.error("  backend\\.venv\\Scripts\\python -m pip install -r backend\\requirements.txt");
      console.error("  backend\\.venv\\Scripts\\python -m pip install --no-deps -r backend\\requirements-xgboost.txt");
    } else {
      console.error("Buat venv dengan Python 3.12 lalu install backend/requirements.txt dan requirements-xgboost.txt.");
    }
    process.exit(1);
  }

  command = python;
  args = process.argv.slice(2);
  cwd = backend;
}

const child = spawn(command, args, { cwd, stdio: "inherit" });
child.on("exit", (code) => process.exit(code ?? 1));
child.on("error", (error) => {
  console.error(error.message);
  process.exit(1);
});
