/**
 * Gas cost of EvidenceLogV2 per batch size, on the in-process Hardhat network.
 *
 *   npx hardhat run scripts/gas_v2.ts
 *
 * One camera seals consecutive batches of 6, 6, 60, 60, 360 and 360 rows
 * (1 min, 10 min, 1 h of 10-second segments). Only the second batch of each
 * size is reported: a camera's first batch turns its lastBatchNo/lastSeq/
 * lastEndMs slots from zero to non-zero, which costs more than every later one.
 * Writes the table to experiments/gas_v2.txt.
 */

import fs from "node:fs";
import path from "node:path";
import { ethers, network } from "hardhat";

const SEGMENT_MS = 10_000;
const ROWS_PER_HOUR = 3600_000 / SEGMENT_MS;
const SIZES: [number, string][] = [
  [6, "1 min"],
  [60, "10 min"],
  [360, "1 h"],
];
const OUT = path.join(__dirname, "..", "experiments", "gas_v2.txt");

function randomHash(): string {
  for (;;) {
    const h = ethers.hexlify(ethers.randomBytes(32));
    if (h !== ethers.ZeroHash) return h;
  }
}

async function main() {
  if (network.name !== "hardhat") throw new Error("run on the in-process hardhat network only");

  const [, submitter] = await ethers.getSigners();
  const v2 = await ethers.deployContract("EvidenceLogV2");
  const deployGas = (await v2.deploymentTransaction()!.wait())!.gasUsed;

  const cam = ethers.keccak256(ethers.toUtf8Bytes("gas-bench-cam"));
  const regGas = (await (await v2.registerCamera(cam, randomHash(), submitter.address)).wait())!.gasUsed;

  let batchNo = 0;
  let seq = 1;
  let startMs = Date.now() - 24 * 3600_000;
  const lines: string[] = [];
  const row = (cols: string[]) => lines.push(cols.map((c, i) => (i === 0 ? c.padEnd(6) : c.padStart(16))).join(""));

  row(["rows", "interval", "gas / batch", "gas / hour", "gas / row"]);
  for (const [n, label] of SIZES) {
    let gas = 0n;
    for (let rep = 0; rep < 2; rep++) {
      const rows = Array.from({ length: n }, (_, i) => ({
        seq: seq + i,
        startMs: startMs + i * SEGMENT_MS,
        durationMs: SEGMENT_MS,
        eventFlag: Math.floor(Math.random() * 3),
        sha256: randomHash(),
        k2a: [randomHash(), randomHash()] as [string, string],
      }));
      const tx = await v2.connect(submitter).sealBatch(cam, ++batchNo, rows, randomHash(), ethers.encodeBytes32String("k2a-edge/2.0.0"));
      gas = (await tx.wait())!.gasUsed; // the second rep overwrites the first
      seq += n;
      startMs += n * SEGMENT_MS;
    }
    const perHour = (gas * BigInt(ROWS_PER_HOUR)) / BigInt(n);
    row([String(n), label, gas.toLocaleString("en-US"), perHour.toLocaleString("en-US"), (gas / BigInt(n)).toLocaleString("en-US")]);
  }
  lines.push("");
  lines.push(`deployment gas:      ${deployGas.toLocaleString("en-US")}`);
  lines.push(`registerCamera gas:  ${regGas.toLocaleString("en-US")}`);
  lines.push(`gas / batch is the second batch of each size (warm camera storage); gas / hour = gas / batch x ${ROWS_PER_HOUR} / rows.`);
  lines.push("hardhat in-process network, solc 0.8.28 viaIR optimizer 200.");

  const text = lines.join("\n") + "\n";
  process.stdout.write(text);
  fs.writeFileSync(OUT, text);
  console.log(`wrote ${path.relative(process.cwd(), OUT)}`);
}

main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
