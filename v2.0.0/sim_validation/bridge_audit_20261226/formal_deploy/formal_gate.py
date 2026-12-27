"""Read-only authorization for the single frozen Paper E release. No Slurm or sampler imports."""
from pathlib import Path
import re
import audit_bridge_gate as a
from audit_bridge_gate import A, O, SP, F, read, decode, check, sha, encode

FORMAL_ENGINE = '137ed6871184fe16ce7720709dd1869dad3e539fd55fe3bd458c773ae5542edd'
FORMAL_SIG = '13975899d6836a2943da73df0dff2dfb66320576685ff4c365ba68a35b8cde43'
# Independently reproducible from both frozen summary copies with a.validate().
BRIDGE_CSV = '97f4e16c103a8ae481139e5380875e9aca22f6a89c7f8468c357a79dcb261de3'
PAIRS_CSV = 'ece8d5dde6998ef18d065390c5d2e8ff95ce47be35167b6e369c8f278646d44b'
DESIGN = 'SHA256SUMS_design.txt'
CARBON = 'CARBON_APPROVAL.json'
AUDIT_SUMS = 'SHA256SUMS_audit.txt'
SEAL = 'bridge_audit.seal'
BIND = {'audit_bridge_gate.py':'audit_script_sha256',a.DEV:'deviation_md_sha256',
        'bridge_audit.csv':'bridge_audit_csv_sha256','grid_pairs_audit.csv':'grid_pairs_audit_csv_sha256',
        'audit_status.json':'audit_status_json_sha256','fullcompare.json':'fullcompare_json_sha256'}
EVIDENCE = [*BIND,SEAL,DESIGN,CARBON,AUDIT_SUMS,'DEVIATION_20261225.md']


def entries(raw):
    result = {}
    for line in raw.decode().splitlines():
        h,name = line.split('  ',1)
        rel = Path(name)
        check(re.fullmatch('[0-9a-f]{64}',h) and not rel.is_absolute() and '..' not in rel.parts
              and str(rel) not in result and rel.parts, 'invalid checksum list: '+name)
        result[str(rel)] = h
    check(result,'empty manifest')
    return result


def review(evidence):
    """Bind external evidence to this deployment. The independent reviewer supplies CARBON_APPROVAL."""
    raw = evidence[SEAL]
    seal = decode(a.unseal(raw,SEAL))
    for k,v in dict(schema='paper-e-bridge-v1',orig_signature=a.ORIG_SIG,speedup_signature=a.SPEEDUP_SIG,
                    orig_summary_seal_sha256=a.SEALS[a.ORIG_SIG],speedup_summary_seal_sha256=a.SEALS[a.SPEEDUP_SIG],
                    orig_bridge_csv_sha256=a.BRIDGE,speedup_bridge_csv_sha256=a.BRIDGE,protocol_sha256=a.PROTOCOL,
                    real_grid45_sha256=a.GRID,bridge_audit_csv_sha256=BRIDGE_CSV,
                    grid_pairs_audit_csv_sha256=PAIRS_CSV).items():
        check(seal[k]==v, 'frozen binding: '+k)
    check(seal['audit_pass'] is True, 'audit not passed')
    sums = entries(evidence[AUDIT_SUMS])
    check(set(sums)==set(BIND)|{SEAL} and sums[SEAL]==sha(raw),'audit checksum inventory')
    for file,key in BIND.items():
        check(sha(evidence[file])==seal[key]==sums[file], 'audit input changed: '+file)
    a.fullcompare(evidence['fullcompare.json'])
    status = decode(evidence['audit_status.json'])
    check(status['audit_pass'] is True and status['results_identical'] is True
          and status['sensitivity_byte_identical'] is True
          and (status['strict_passed'],status['groups'],status['pairs'],status['fullcompare_blocks'])==
          (72,72,1440,24240),'audit status')
    design = entries(evidence[DESIGN])
    for name in ('audit_bridge_gate.py',a.DEV,'DEVIATION_20261225.md'):
        check(sha(evidence[name])==design[name], 'unreviewed file '+name)
    approval = decode(evidence[CARBON])
    check(approval['reviewer']=='Carbon' and approval['decision']=='PASS'
          and approval['bridge_audit_seal_sha256']==sha(raw)
          and approval['design_sha256']==sha(evidence[DESIGN]),'Carbon approval absent or stale')
    return dict(bridge_audit_seal_sha256=sha(raw),carbon_sha256=sha(evidence[CARBON]),
                design_sha256=sha(evidence[DESIGN]),audit_sums_sha256=sha(evidence[AUDIT_SUMS]))


def external():
    evidence = {name:read(A/name) for name in EVIDENCE}
    proof = review(evidence)
    for base,sig in ((O,a.ORIG_SIG),(SP,a.SPEEDUP_SIG)):
        pre = base/'work/sim_validation/pretest_run'
        check(sha(encode(decode(read(pre/'manifest.json'))))==sig,'production signature '+str(base))
        a.summary_index(read(pre/'summary.seal'),sig)
        check(sha(read(pre/'summary/bridge.csv'))==a.BRIDGE,'archived bridge '+str(base))
    return proof,evidence


def verify():
    # Called by the deployed summarize.confirm_bridge(), prepare, ready and submit preflight.
    import stage
    check(stage.BASE==F==Path.cwd() and Path(__file__)==F/'code/formal_gate.py'
          and Path(a.__file__)==F/'code/audit_bridge_gate.py', 'wrong deployment or module')
    proof,evidence = external()
    check(decode(read(F/'provenance/authorization.json'))==proof,'review differs from deployment')
    check(sha(read(F/'code/audit_bridge_gate.py'))==sha(evidence['audit_bridge_gate.py']),'audit code')
    check(sha(read(F/'code/formal_gate.py'))==entries(evidence[DESIGN])['formal_deploy/formal_gate.py'],
          'changed verifier')
    check(sha(read(stage.S/'code/engine.py'))==FORMAL_ENGINE,'engine guard')
    check(decode(read(stage.S/'deployment.json'))['signature_sha256']==FORMAL_SIG,'formal identity')
    a.real(stage.S)
    check(not (stage.S/'pretest_run').exists() and not (stage.S/'pretest_run').is_symlink(),
          'formal release must have no pretest tree')
    return proof
