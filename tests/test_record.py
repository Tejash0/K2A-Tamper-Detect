import json

import gen_merkle_vectors
import pytest

from k2a import record as r

CAM = r.camera_id("cam-test")
DEP = r.Deployment.of(31337, "0x" + "11" * 20)


def row(seq=1, **kw):
    base = dict(
        seq=seq,
        start_ms=1000,
        duration_ms=10_000,
        event_flag=0,
        sha256="0x" + "ab" * 32,
        k2a="0x" + "cd" * 32,
    )
    return r.Row(**{**base, **kw})


def test_fixture_matches_code():
    with open(gen_merkle_vectors.OUT) as f:
        assert json.load(f) == gen_merkle_vectors.vectors(), "re-run scripts/gen_merkle_vectors.py"


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 7, 8, 13, 360, r.MAX_ROWS])
def test_every_proof_verifies_and_tampering_fails(n):
    rows = [row(seq=i + 1) for i in range(n)]
    leaves = [r.leaf(CAM, x) for x in rows]
    root = r.merkle_root(leaves)
    for i in range(n):
        proof = r.merkle_proof(leaves, i)
        assert r.verify_segment(CAM, rows[i], proof, root)
        assert not r.verify_segment(CAM, row(seq=i + 1, event_flag=1), proof, root)
        assert not r.verify_segment(r.camera_id("other"), rows[i], proof, root)
    if n > 1:
        assert not r.verify_segment(CAM, rows[0], [], root)


def test_batch_size_limits_and_zero_root():
    with pytest.raises(ValueError):
        r.merkle_root([])
    with pytest.raises(ValueError):
        r.merkle_root([r.leaf(CAM, row())] * (r.MAX_ROWS + 1))
    assert not r.verify_segment(CAM, row(), [], r.ZERO32)
    with pytest.raises(ValueError):
        r.leaf(r.ZERO32, row())


def test_leaf_binds_camera_and_every_field():
    base = r.leaf(CAM, row())
    assert r.leaf(r.camera_id("other"), row()) != base
    for change in [
        dict(seq=2),
        dict(start_ms=1001),
        dict(duration_ms=9_999),
        dict(event_flag=2),
        dict(sha256="0x" + "ac" * 32),
        dict(k2a="0x" + "ce" * 32),
    ]:
        assert r.leaf(CAM, row(**change)) != base, change


def test_zero_k2a_is_legal():
    row(k2a="0x" + "00" * 32)  # a black segment can hash to zero; its SHA-256 never can


@pytest.mark.parametrize(
    "bad",
    [
        dict(seq=0),
        dict(duration_ms=0),
        dict(event_flag=3),
        dict(sha256="0xAB" + "ab" * 31),
        dict(k2a="0x12"),
        dict(sha256="0x" + "00" * 32),
        dict(start_ms=2**64 - 5_000),
    ],
)
def test_row_rejects_invalid(bad):
    with pytest.raises(ValueError):
        row(**bad)


def test_batch_and_row_signatures(tmp_path):
    key = r.new_key()
    path = tmp_path / "cam.key"
    r.save_key(key, str(path))
    assert oct(path.stat().st_mode & 0o777) == "0o600"
    with pytest.raises(FileExistsError):
        r.save_key(key, str(path))  # never overwrites an existing key
    loaded = r.load_key(str(path))
    pub = r.public_bytes(loaded)
    assert pub == r.public_bytes(key)

    root = r.merkle_root([r.leaf(CAM, row())])
    notes = [bytes(range(128)), bytes(128)]
    sig = r.sign_batch(loaded, DEP, CAM, 7, root, notes)
    assert r.verify_batch(pub, sig, DEP, CAM, 7, root, notes)
    for other in (notes[::-1], notes[:1], [b"\x01" + notes[0][1:], notes[1]], [b"".join(notes)]):
        assert not r.verify_batch(pub, sig, DEP, CAM, 7, root, other)
    assert not r.verify_batch(pub, sig, DEP, CAM, 8, root, notes)
    assert not r.verify_batch(r.public_bytes(r.new_key()), sig, DEP, CAM, 7, root, notes)
    other_chain = r.Deployment(DEP.chain_id + 1, DEP.address)
    other_contract = r.Deployment.of(DEP.chain_id, "0x" + "22" * 20)
    assert not r.verify_batch(
        pub, sig, other_chain, CAM, 7, root, notes
    )  # no cross-deployment replay
    assert not r.verify_batch(pub, sig, other_contract, CAM, 7, root, notes)
    with pytest.raises(ValueError):
        r.sign_batch(loaded, DEP, CAM, 0, root, notes)

    rsig = r.sign_row(loaded, DEP, CAM, row(), notes[0])
    assert r.verify_row(pub, rsig, DEP, CAM, row(), notes[0])
    assert not r.verify_row(pub, rsig, DEP, CAM, row(), notes[1])
    assert not r.verify_row(pub, rsig, DEP, CAM, row(), b"")
    with pytest.raises(ValueError):
        r.sign_row(loaded, DEP, CAM, row(), b"")
    assert not r.verify_row(
        pub, sig, DEP, CAM, row(), notes[0]
    )  # a batch signature is not a row one
    assert len(r.sig_hash(sig)) == 32 and len(r.pq_key_hash(pub)) == 32


def test_alert_signatures_bind_every_field_and_the_deployment():
    key = r.new_key()
    pub = r.public_bytes(key)
    sig = r.sign_alert(key, DEP, CAM, 1_000, "motion")
    assert r.verify_alert(pub, sig, DEP, CAM, 1_000, "motion")
    assert not r.verify_alert(pub, sig, DEP, CAM, 1_001, "motion")
    assert not r.verify_alert(pub, sig, DEP, CAM, 1_000, "person")
    assert not r.verify_alert(pub, sig, DEP, r.camera_id("other"), 1_000, "motion")
    assert not r.verify_alert(
        pub, sig, r.Deployment(DEP.chain_id + 1, DEP.address), CAM, 1_000, "motion"
    )
    root = r.merkle_root([r.leaf(CAM, row())])
    assert not r.verify_alert(
        pub, r.sign_batch(key, DEP, CAM, 1, root, [bytes(128)]), DEP, CAM, 1_000, "motion"
    )
