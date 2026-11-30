"""Disk race/budget regression and immutable real corpus checks; no fake metrics."""
import errno, os, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import resume_v5_labels as r


class DiskAndBudget(unittest.TestCase):
    def test_single_cli_entry(self):
        import ast
        tree=ast.parse((ROOT/'scripts/resume_v5_labels.py').read_text())
        guards=[n for n in tree.body if isinstance(n,ast.If) and '__main__' in ast.unparse(n.test)]
        self.assertEqual(len(guards),1)
    def test_existing_files_count(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'ledger.json').write_text('actual');(p/'ledger.json.tmp').write_text('temporary')
            self.assertEqual(r.apparent_bytes(p),p.stat().st_size+6+9)
    def test_disappearing_atomic_temp_is_safe(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);f=p/'ledger.json.tmp';f.write_text('x');real=os.stat
            def stat(path,*a,**kw):
                if str(path)==str(f):raise FileNotFoundError(errno.ENOENT,'atomic rename',str(path))
                return real(path,*a,**kw)
            with patch.object(r.os,'stat',side_effect=stat):self.assertEqual(r.apparent_bytes(p),real(p).st_size)
    def test_missing_persistent_file_is_not_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);f=p/'ledger.json';f.write_text('x');real=os.stat
            def stat(path,*a,**kw):
                if str(path)==str(f):raise FileNotFoundError(errno.ENOENT,'missing',str(path))
                return real(path,*a,**kw)
            with patch.object(r.os,'stat',side_effect=stat),self.assertRaises(FileNotFoundError):r.apparent_bytes(p)
    def test_permission_error_is_not_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);f=p/'ledger.json.tmp';f.write_text('x');real=os.stat
            def stat(path,*a,**kw):
                if str(path)==str(f):raise PermissionError(errno.EACCES,'denied')
                return real(path,*a,**kw)
            with patch.object(r.os,'stat',side_effect=stat),self.assertRaises(PermissionError):r.apparent_bytes(p)
    def test_unsettled_model_charge(self):
        self.assertEqual(r.pending_upper({'pending_model':{'max_tokens':978}})['tokens'],978)
        with self.assertRaises(ValueError):r.pending_upper({'pending_transition':{'maximum':5}})
    def test_global_and_phase_caps_both_retained(self):
        o={'global_limits':dict.fromkeys(r.METRICS,100),'phase_limits':{'new_train':dict.fromkeys(r.METRICS,70)}}
        actual=r.remaining_limits(o,dict.fromkeys(r.METRICS,60),dict.fromkeys(r.METRICS,3),dict.fromkeys(r.METRICS,40))
        self.assertEqual(actual,dict.fromkeys(r.METRICS,27))


class RealRetainedCorpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=r.read(ROOT/r.CONFIG);cls.receipt=r.verify_seals(cls.cfg)
        cls.cs,cls.ls,cls.ps=r.corpus(verify=True)
    def test_no_repeat_and_fixed_role(self):
        labelled={l['case_id'] for l in self.ls};lookup={c['case_id']:c for c in self.cs}
        tasks=self.receipt['remaining_tasks'];self.assertEqual(len(tasks),45)
        selected=[s['case_id'] for t in tasks for s in t['selected']]
        self.assertEqual(len(selected),446);self.assertFalse(labelled&set(selected))
        self.assertEqual({lookup[k]['role'] for k in selected},{'probe_train'})
    def test_known_help_and_unknown_preserved(self):
        self.assertEqual(sum(l['label']=='help' and l['role']=='probe_train' for l in self.ls),21)
        self.assertEqual(sum(l['label']=='help' and l['role']=='probe_validation' for l in self.ls),8)
        self.assertGreaterEqual(sum(l['label']=='unknown' for l in self.ls),140)
    def test_actual_pending_and_no_training(self):
        self.assertEqual(self.receipt['prior_unresolved_upper']['tokens'],4080)
        self.assertEqual(len(self.receipt['unresolved_requests']),4)
        self.assertTrue(self.receipt['no_probe_training'])
        self.assertTrue(self.receipt['retained_audit']['no_future_features'])
    def test_model_sampling_and_split_unchanged(self):
        old=r.read(ROOT/r.retained.CONFIG)
        for k in ['actor_config','memory_snapshot','memory_sha256','sampling_nll_thresholds','split','split_sha256','reviewer_seed','source_rollout_seed','continuation_seeds','confirmation_seeds']:
            self.assertEqual(self.cfg[k],old[k])
        self.assertEqual(self.cfg['wall_seconds'],86400)


if __name__=='__main__':unittest.main()
