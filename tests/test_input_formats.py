"""
Tests for reading .gro and mmCIF inputs (input_as_pdb, which uses MemPrO's reader).

Run from the repository root with:  python -m unittest discover tests
"""

import argparse
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from memprod.MemPrOD import input_as_pdb, is_dummy  # noqa: E402

# A few atoms of an oriented protein (A), one of MemPrO's dummy membrane beads and a water
ATOMS = [
    ("N", "MET", 1, (1.0, 2.0, 3.0)),
    ("CA", "MET", 1, (2.0, 2.0, 3.0)),
    ("CA", "HSD", 2, (5.8, 2.0, 3.0)),
    ("BB", "DUM", 3, (0.0, 0.0, 15.0)),
    ("OW", "SOL", 4, (9.0, 9.0, 9.0)),
]


class TestInputFormats(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def convert(self, path):
        args = argparse.Namespace(file_name=path)
        fn = input_as_pdb(args, self.tmp + "/")
        self.assertEqual(args.file_name, fn)
        with open(fn) as fh:
            return [l for l in fh if l.startswith(("ATOM", "HETATM"))]

    def test_pdb_is_used_as_it_is(self):
        args = argparse.Namespace(file_name="oriented_rank_1.pdb")
        self.assertEqual(input_as_pdb(args, self.tmp + "/"), "oriented_rank_1.pdb")

    def test_gro(self):
        path = os.path.join(self.tmp, "oriented.gro")
        with open(path, "w") as out:
            out.write("test\n%5d\n" % len(ATOMS))
            for serial, (name, res, resid, xyz) in enumerate(ATOMS, 1):
                out.write("%5d%-5s%5s%5d%8.3f%8.3f%8.3f\n" % (resid, res, name, serial, *[v / 10 for v in xyz]))
            out.write("   5.00000   5.00000   5.00000\n")
        lines = self.convert(path)
        self.assertEqual([l[:6].strip() for l in lines], ["ATOM", "ATOM", "ATOM", "HETATM", "HETATM"])
        self.assertEqual(lines[2][17:20], "HIS")
        self.assertAlmostEqual(float(lines[1][30:38]), 2.0, places=3)
        # The dummy membrane is still recognised, and left out as from a PDB
        self.assertEqual([is_dummy(l) for l in lines], [False, False, False, True, False])

    def test_cif(self):
        path = os.path.join(self.tmp, "oriented.cif")
        with open(path, "w") as out:
            out.write("data_x\nloop_\n_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
                      "_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n"
                      "_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n")
            for name, res, resid, xyz in ATOMS[:3]:
                out.write("ATOM %s %s A %d %.3f %.3f %.3f 50.0\n" % (name, res, resid, *xyz))
            out.write("#\n")
        lines = self.convert(path)
        self.assertEqual(len(lines), 3)
        self.assertEqual(float(lines[0][60:66]), 50.0)
        self.assertEqual(lines[0][21], "A")

    def test_unreadable_file_stops_with_an_error(self):
        path = os.path.join(self.tmp, "empty.cif")
        with open(path, "w") as out:
            out.write("data_x\n")
        with self.assertRaises(SystemExit):
            self.convert(path)


if __name__ == "__main__":
    unittest.main()
