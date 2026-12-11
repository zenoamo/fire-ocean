// SPDX-License-Identifier: GPL-3.0-or-later
// Fire Ocean <-> AegisProof-mini integration bridge.
//
// The two repositories stay independent: no AegisProof-mini code is
// copied into Fire Ocean.  This adapter loads AegisProof-mini as an
// external security foundation (Poseidon commitments, ML-DSA-87
// authenticity, pinned circom toolchain) from a sibling checkout or
// from $AEGISPROOF_MINI_PATH, and speaks a small JSON protocol on
// stdin/stdout so the Python side (fire_ocean/aegis.py) never links
// against its internals.  The exchange format for third parties is
// the attestation bundle documented in docs/aegis-integration.md;
// a verifier needs only the bundle plus the verification key whose
// SHA-256 the bundle pins.
//
// Commands (one JSON object on stdin, one on stdout):
//   info           -> {aegisRoot, aegisVersion}
//   setup          -> compile decision circuit + development
//                     ceremony (cached in security/build/)
//   prove          -> {witness} => {proof, publicSignals,
//                     vkeySha256, constraints}
//   verify         -> {proof, publicSignals, vkeySha256} => {ok}
//   poseidon       -> {inputs: [field strings]} => {hash}
//   mldsa-keygen   -> {secretKey, publicKey} (hex; caller owns it)
//   mldsa-sign     -> {secretKey, digest} (hex) => {signature}
//   mldsa-verify   -> {publicKey, signature, digest} => {ok}
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const fireOceanRoot = path.resolve(here, "..");
const buildDir = path.join(here, "build");
const MAX_INPUT_BYTES = 1024 * 1024;
const FIELD_MODULUS =
  21888242871839275222246405745257275088548364400416034343698204186575808495617n;

function fail(message) {
  process.stdout.write(JSON.stringify({ ok: false, error: message }) + "\n");
  process.exit(1);
}

function aegisRoot() {
  const candidates = [
    process.env.AEGISPROOF_MINI_PATH,
    path.resolve(fireOceanRoot, "..", "AegisProof-mini"),
  ].filter(Boolean);
  for (const candidate of candidates) {
    try {
      const pkg = JSON.parse(
        fs.readFileSync(path.join(candidate, "package.json"), "utf8"));
      if (pkg.name === "aegisproof-mini") return candidate;
    } catch { /* try next */ }
  }
  fail("AegisProof-mini checkout not found; set AEGISPROOF_MINI_PATH");
}

const root = aegisRoot();
const requireFromAegis = createRequire(path.join(root, "package.json"));
const snarkjs = requireFromAegis("snarkjs");
const { poseidonHash } = await import(
  pathToFileURL(path.join(root, "src", "commitment.js")).href);
const mldsa = await import(
  pathToFileURL(path.join(root, "src", "authenticity", "mldsa.js")).href);
const { ensureCircom } = await import(
  pathToFileURL(path.join(root, "scripts", "ensure-circom.js")).href);

function fieldString(value, label) {
  if (typeof value !== "string" || !/^(0|[1-9][0-9]*)$/.test(value)) {
    fail(`${label} is not a canonical field string`);
  }
  if (BigInt(value) >= FIELD_MODULUS) fail(`${label} out of field range`);
  return value;
}

function sha256File(filePath) {
  return createHash("sha256").update(fs.readFileSync(filePath)).digest("hex");
}

async function setup() {
  fs.mkdirSync(buildDir, { recursive: true });
  const circuit = path.join(here, "circuit", "decision.circom");
  const r1cs = path.join(buildDir, "decision.r1cs");
  const wasm = path.join(buildDir, "decision_js", "decision.wasm");
  const zkey = path.join(buildDir, "decision.zkey");
  const vkeyPath = path.join(buildDir, "decision_vkey.json");
  const manifestPath = path.join(buildDir, "ceremony-manifest.json");

  const circuitHash = sha256File(circuit);
  let manifest = null;
  try { manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8")); } catch {}
  if (manifest?.circuitHash === circuitHash && fs.existsSync(r1cs)
      && fs.existsSync(wasm) && fs.existsSync(zkey)
      && fs.existsSync(vkeyPath)
      && manifest?.r1csHash === sha256File(r1cs)) {
    return { r1cs, wasm, zkey, vkeyPath, cached: true };
  }
  const circom = await ensureCircom();
  const compile = spawnSync(circom, [
    circuit,
    "--r1cs", "--wasm",
    "-o", buildDir,
    "-l", path.join(root, "node_modules", "circomlib", "circuits"),
  ], { encoding: "utf8" });
  if (compile.status !== 0) {
    fail(`circom failed: ${(compile.stderr || compile.stdout || "").slice(-500)}`);
  }
  const r1csHash = sha256File(r1cs);
  // Development ceremony only: single contributor, fixed entropy
  // labels.  Production use needs a real multi-party ceremony;
  // see docs/aegis-integration.md.
  const power = 11; // 1464 constraints; 2^11 = 2048 domain
  const curve = await snarkjs.curves.getCurveFromName("bn128");
  const ptau0 = path.join(buildDir, "pot_0000.ptau");
  const ptau1 = path.join(buildDir, "pot_0001.ptau");
  const ptauFinal = path.join(buildDir, "pot_final.ptau");
  await snarkjs.powersOfTau.newAccumulator(curve, power, ptau0);
  await snarkjs.powersOfTau.contribute(
    ptau0, ptau1, "fire-ocean-decision-dev", "fire-ocean-decision-dev-entropy");
  await snarkjs.powersOfTau.preparePhase2(ptau1, ptauFinal);
  const zkey0 = path.join(buildDir, "decision_0000.zkey");
  await snarkjs.zKey.newZKey(r1cs, ptauFinal, zkey0);
  await snarkjs.zKey.contribute(
    zkey0, zkey, "fire-ocean-decision-dev", "fire-ocean-decision-dev-entropy-2");
  const vkey = await snarkjs.zKey.exportVerificationKey(zkey);
  fs.writeFileSync(vkeyPath, JSON.stringify(vkey, null, 2) + "\n");
  fs.writeFileSync(manifestPath, JSON.stringify(
    { circuitHash, r1csHash, ceremony: "development-single-contributor" },
    null, 2) + "\n");
  await curve.terminate();
  return { r1cs, wasm, zkey, vkeyPath, cached: false };
}

const WITNESS_FIELDS = [
  "claimField", "commitment", "outcome", "ruleVersion",
  "evidenceField", "salt",
  "tierW", "repW", "indW", "tierL", "repL", "indL",
];

async function main() {
  const chunks = [];
  let size = 0;
  for await (const chunk of process.stdin) {
    size += chunk.length;
    if (size > MAX_INPUT_BYTES) fail("input too large");
    chunks.push(chunk);
  }
  let request;
  try {
    request = JSON.parse(Buffer.concat(chunks).toString("utf8"));
  } catch {
    fail("input is not JSON");
  }
  const command = request.command;

  if (command === "info") {
    const pkg = JSON.parse(
      fs.readFileSync(path.join(root, "package.json"), "utf8"));
    return { ok: true, aegisRoot: root, aegisVersion: pkg.version };
  }
  if (command === "poseidon") {
    if (!Array.isArray(request.inputs) || request.inputs.length < 1
        || request.inputs.length > 16) fail("inputs must be 1..16 field strings");
    const inputs = request.inputs.map(
      (v, i) => BigInt(fieldString(v, `inputs[${i}]`)));
    return { ok: true, hash: await poseidonHash(inputs) };
  }
  if (command === "setup") {
    const artifacts = await setup();
    return { ok: true, cached: artifacts.cached,
             vkeySha256: sha256File(artifacts.vkeyPath) };
  }
  if (command === "prove") {
    const witness = {};
    for (const field of WITNESS_FIELDS) {
      witness[field] = fieldString(request.witness?.[field], field);
    }
    const artifacts = await setup();
    let generated;
    try {
      generated = await snarkjs.groth16.fullProve(
        witness, artifacts.wasm, artifacts.zkey);
    } catch (err) {
      fail(`proof generation failed (constraint not satisfied?): ${
        String(err?.message ?? err).slice(-300)}`);
    }
    return {
      ok: true,
      proof: generated.proof,
      publicSignals: generated.publicSignals,
      vkeySha256: sha256File(artifacts.vkeyPath),
    };
  }
  if (command === "verify") {
    const artifacts = await setup();
    const vkeySha256 = sha256File(artifacts.vkeyPath);
    if (request.vkeySha256 !== vkeySha256) {
      return { ok: true, verified: false,
               reason: "verification key hash mismatch" };
    }
    if (!Array.isArray(request.publicSignals)
        || request.publicSignals.length !== 4) {
      return { ok: true, verified: false, reason: "publicSignals length" };
    }
    const publicSignals = request.publicSignals.map(
      (v, i) => fieldString(v, `publicSignals[${i}]`));
    const vkey = JSON.parse(fs.readFileSync(artifacts.vkeyPath, "utf8"));
    let verified = false;
    try {
      verified = await snarkjs.groth16.verify(
        vkey, publicSignals, request.proof) === true;
    } catch {
      verified = false;
    }
    return { ok: true, verified };
  }
  if (command === "mldsa-keygen") {
    const { secretKey, publicKey } = mldsa.generateKeyPair();
    return { ok: true, secretKey: mldsa.toHex(secretKey),
             publicKey: mldsa.toHex(publicKey) };
  }
  if (command === "mldsa-sign") {
    const secretKey = mldsa.fromHex(request.secretKey);
    const digest = mldsa.fromHex(request.digest, 32);
    return { ok: true,
             signature: mldsa.toHex(mldsa.signDigest(secretKey, digest)) };
  }
  if (command === "mldsa-verify") {
    const ok = mldsa.verifyDigest(
      mldsa.fromHex(request.publicKey),
      mldsa.fromHex(request.signature),
      mldsa.fromHex(request.digest, 32));
    return { ok: true, verified: ok };
  }
  fail(`unknown command: ${String(command)}`);
}

try {
  const result = await main();
  process.stdout.write(JSON.stringify(result) + "\n");
  process.exit(0);
} catch (err) {
  fail(String(err?.message ?? err).slice(-500));
}
