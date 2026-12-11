pragma circom 2.2.2;

include "poseidon.circom";
include "comparators.circom";
include "bitify.circom";

// Fire Ocean decision attestation (rule version 1).
//
// Statement proved, without revealing the evidence or the axes:
//   "There exist adjudication axes for a winning claim and a rival
//    claim, and an evidence-set digest, all bound into the public
//    Poseidon commitment together with the public claim digest,
//    such that applying Fire Ocean's predeclared adjudication rule
//    (executed validity tier, then source reputation, then source
//    independence -- lexicographic, ties abstain) to those axes
//    yields exactly the public outcome."
//
// Public inputs:
//   claimField   field element derived (off-circuit, SHA-256) from
//                the canonical claim triple; the claim itself is
//                public in the attestation bundle.
//   commitment   Poseidon(claimField, evidenceField, tierW, repW,
//                indW, tierL, repL, indL, salt)
//   outcome      1 = winner strictly stronger, 0 = tie (abstain),
//                2 = rival strictly stronger
//   ruleVersion  must be 1; a future rule gets a new circuit.
//
// Private inputs: evidenceField (SHA-256-derived digest of the
// canonical evidence set, computed off-circuit), the two claims'
// axes (tier 0..3, reputation in milli-units 0..1000, independence
// in milli-units 0..64000), and a random salt.
//
// What this does NOT prove (see docs/aegis-integration.md): that
// evidenceField really is the digest of the real evidence, that the
// axes were computed correctly from that evidence, or that the
// commitment was created at decision time.  Those are anchored by
// the sealed audit chain, not by this circuit.
template Decision() {
    signal input claimField;
    signal input commitment;
    signal input outcome;
    signal input ruleVersion;

    signal input evidenceField;
    signal input salt;
    signal input tierW;
    signal input repW;
    signal input indW;
    signal input tierL;
    signal input repL;
    signal input indL;

    ruleVersion === 1;

    // Range constraints.
    component tierWBits = Num2Bits(2);
    tierWBits.in <== tierW;
    component tierLBits = Num2Bits(2);
    tierLBits.in <== tierL;
    component repWBits = Num2Bits(10);
    repWBits.in <== repW;
    component repLBits = Num2Bits(10);
    repLBits.in <== repL;
    component repWMax = LessEqThan(11);
    repWMax.in[0] <== repW;
    repWMax.in[1] <== 1000;
    repWMax.out === 1;
    component repLMax = LessEqThan(11);
    repLMax.in[0] <== repL;
    repLMax.in[1] <== 1000;
    repLMax.out === 1;
    component indWBits = Num2Bits(16);
    indWBits.in <== indW;
    component indLBits = Num2Bits(16);
    indLBits.in <== indL;
    component indWMax = LessEqThan(17);
    indWMax.in[0] <== indW;
    indWMax.in[1] <== 64000;
    indWMax.out === 1;
    component indLMax = LessEqThan(17);
    indLMax.in[0] <== indL;
    indLMax.in[1] <== 64000;
    indLMax.out === 1;

    // Lexicographic comparison, both directions.
    component gtTier = GreaterThan(2);
    gtTier.in[0] <== tierW;
    gtTier.in[1] <== tierL;
    component ltTier = GreaterThan(2);
    ltTier.in[0] <== tierL;
    ltTier.in[1] <== tierW;
    component eqTier = IsEqual();
    eqTier.in[0] <== tierW;
    eqTier.in[1] <== tierL;

    component gtRep = GreaterThan(10);
    gtRep.in[0] <== repW;
    gtRep.in[1] <== repL;
    component ltRep = GreaterThan(10);
    ltRep.in[0] <== repL;
    ltRep.in[1] <== repW;
    component eqRep = IsEqual();
    eqRep.in[0] <== repW;
    eqRep.in[1] <== repL;

    component gtInd = GreaterThan(16);
    gtInd.in[0] <== indW;
    gtInd.in[1] <== indL;
    component ltInd = GreaterThan(16);
    ltInd.in[0] <== indL;
    ltInd.in[1] <== indW;

    signal eqTierRep;
    eqTierRep <== eqTier.out * eqRep.out;
    signal gtStep2;
    gtStep2 <== eqTier.out * gtRep.out;
    signal gtStep3;
    gtStep3 <== eqTierRep * gtInd.out;
    signal ltStep2;
    ltStep2 <== eqTier.out * ltRep.out;
    signal ltStep3;
    ltStep3 <== eqTierRep * ltInd.out;

    // The three terms are mutually exclusive bits, so the sums are
    // bits: gt = winner strictly stronger, lt = rival stronger.
    signal gt;
    gt <== gtTier.out + gtStep2 + gtStep3;
    signal lt;
    lt <== ltTier.out + ltStep2 + ltStep3;

    outcome === gt + 2 * lt;

    // Commitment binds claim, evidence digest, both axes, salt.
    component hasher = Poseidon(9);
    hasher.inputs[0] <== claimField;
    hasher.inputs[1] <== evidenceField;
    hasher.inputs[2] <== tierW;
    hasher.inputs[3] <== repW;
    hasher.inputs[4] <== indW;
    hasher.inputs[5] <== tierL;
    hasher.inputs[6] <== repL;
    hasher.inputs[7] <== indL;
    hasher.inputs[8] <== salt;
    commitment === hasher.out;
}

component main {public [claimField, commitment, outcome, ruleVersion]} = Decision();
