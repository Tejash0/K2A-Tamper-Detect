import { buildModule } from "@nomicfoundation/hardhat-ignition/modules";

const EvidenceLogV2Module = buildModule("EvidenceLogV2Module", (m) => {
  // Deploy the EvidenceLogV2 contract (no constructor arguments; deployer becomes admin)
  const evidenceLogV2 = m.contract("EvidenceLogV2");

  return { evidenceLogV2 };
});

export default EvidenceLogV2Module;
