# MemPrOD

<p>
  <img src="assets/logo.svg" alt="MemPrOD logo" width="310">
</p>

MemPrOD: Membrane Protein Orientation and Distortions is a program that predicts the distortions of a lipid bilayer around a membrane protein. A paper describing MemPrOD is in preparation; MemPrOD builds on MemPrO ([Parrag & Stansfeld, J. Chem. Theory Comput. 2025](https://doi.org/10.1021/acs.jctc.5c01433)). 

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pstansfeld/MemPrO/blob/main/MemPrO_Colab.ipynb)

The following reference informed the parameters used in this code:

**Martini forcefield:**
Siewert J ; Marrink et al. “The MARTINI force field The MARTINI Force Field: Coarse Grained Model for Biomolecular Simulations”. In: (2007). [Paper](https://pubs.acs.org/doi/10.1021/jp071097f)

## Installation
To install MemPrOD run the following:
>pip install memprod

This will install MemPrO, Insane4MemPrO and MemPrOD. For NVIDIA GPU support in the MemPrO parts (Linux, CUDA 12), use:
>pip install "memprod[gpu]"

Otherwise, clone the GitHub repository and install it with `pip install .` from the repository folder. Python 3.11 or later is required; this installs MemPrO 0.6.0 or later, JAX (0.6.0–0.12) and SciPy.

The Martini 3 force field bundled with MemPrO is used by default. To use a different one, supply it with `-itp`, or set the following environment variable (for Linux users):

>export PATH_TO_MARTINI=PATH/TO/MARTINI3

### Google Colab

MemPrOD can be run without installing anything locally, using the [MemPrO Colab notebook](https://colab.research.google.com/github/pstansfeld/MemPrO/blob/main/MemPrO_Colab.ipynb). Tick **Run_MemPrOD** in its Settings cell, then use *Runtime → Run all*: the notebook orients the protein with MemPrO, runs MemPrOD on the top-ranked orientation (with MemPrO's dummy membrane removed), and shows the deformation maps. This covers single-membrane systems, as MemPrOD does.

## Outputs

MemPrOD is intended to run on either CG or atomistic PDB (or `.gro`/`.cif`) files of an oriented protein, e.g. `oriented_rank_1.pdb` from MemPrO, or `oriented.pdb` from MemPrO `-sl`. MemPrO's dummy membrane (`DUM`) beads are left out automatically; the protein without them is written to `protein.pdb` in the output folder. From an `oriented.pdb` written by MemPrO `-sl`, the membrane thickness (`-mt`) and, for a double membrane, the distance between the membranes and the outer thickness (`-dm`, `-mt_o`) are read from its `REMARK MemPrO` lines unless given on the command line.

MemPrOD will output the following data:

* Membrane_Data - A folder that contains additional data, mainly .npz files for building CG systems with distortions using Insane4MemPrO.
  
    * All_beads.pdb - A pdb file containing all beads used in calculations. Mostly for debugging.
      
    * Surface.pdb - A pdb file showing the surface beads calculated. Again, mostly for debugging
      
* LocData - A folder of .npz files with the upper and lower leaflet heights of each membrane segment (TopData, BotData), masks that are 1 for segments kept and 0 for segments removed because they lie inside the protein (TopBan, BotBan), and the grid coordinates (Xlin, Ylin).
  
* AcylTail_contacts.pdb - A pdb file of the original input with b-factors as acyl tail contacts. This is still WIP.
  
* HeadGroup_contacts.pdb - As above but with b-factors as head group contacts. This is still WIP.
  
* Deformations.pdb - A pdb file containing a representation of the deformations only.
  
* Deformations_Lower.svg - A height map of the deformations in the lower leaflet.
  
* Deformations_Upper.svg - As above but for the upper leaflet.
  
* Charge_Lower.svg - A graph of the charge in the lower leaflet, calculated after deformations.
  
* Charge_Upper.svg - As above but for the upper leaflet.
  
* Potential_Lower.svg - A graph of the potential of each membrane segment in the lower leaflet.
  
* Potential_Upper.svg - As above but for the upper leaflet.
  
* Run_command.txt - A text file containing the full run command for later reference.

* Energy.txt - The energy of the predicted membrane compared with a flat membrane and with no protein (see [Energy report](#energy-report-experimental)). Also printed in the log; with `-sl` it is only printed.

* Topology - For atomistic inputs, a folder with the topology of each chain as on MemProtMD (topology_chain_X.png, topology.json, residues.csv; see `mempro-topology` in the MemPrO README): helices and strands as arrows by height, the number of transmembrane helices and strands, and the membrane lines following the predicted upper and lower surfaces. The spans are counted with MemPrO's flat boundaries: those of `info_rank_N.txt` if it is in the folder of the input, otherwise `-mt` about z = 0. A warning is printed if MemPrOD moved the membrane more than 2 A from there. Which spans are lipid-facing is a geometric estimate. Needs a MemPrO version with `mempro-topology`; turn off with `-notopo`.

With `-dm` (two membranes) the output folder holds `Inner/` (the membrane at -z) and `Outer/` (the membrane at +z), each with all of the above for that membrane, its part of the protein (`protein_part.pdb`) and `Membrane_Data/Membrane_centre.npz`, and a `Deformations.pdb` with both membranes' surfaces in the input's frame.

## Curved membranes

A protein oriented by MemPrO `-c` can sit in a curved membrane: a sphere, for example a bowl for Piezo, or one with a curvature along x and another along y, as for an ATP synthase dimer. MemPrOD reads the curvatures from the input MemPrO wrote (or from `-curv`) and predicts the deformations about that membrane. The protein is unrolled about it, so that a bead's height is its height along the membrane's normal and its x,y the distance along the membrane from the z axis, and the model then runs as for a flat membrane.

* `Deformations.pdb` and the contact files are in the input's frame, so the surfaces can be viewed with the protein.
* The maps (`Membrane_Data`, `LocData`, the .svg files), `All_beads.pdb` and `Surface.pdb` are unrolled. `Membrane_Data/Curvature.npz` holds the curvatures along x and y (1/A), which Insane4MemPrO `-def` uses to build the system.
* The membrane's depth is held where MemPrO put it unless `-zmax` is given, as depth and curvature were fitted together.
* The unrolling is exact at the midplane. Lateral distances elsewhere are out by the height over the radius, about 20% at the head groups for a radius of 100 A, so tight curvature is approximate. The radius must be over 55 A.
* Two unequal curvatures (MemPrO 0.10 or later) are unrolled as a patch of a torus. Distances are exact along the two axes and close to exact between them; the membrane is not turned about z in the fit, as its directions are fixed.
* No topology is written, and `-dm` cannot be combined with it.

## Flags
MemPrOD takes the following flags as input:

-h, --help : This will display a help message with all possible flags and some information on their use.

-f, --file_name : (Required) This is the name of the input file for the protein that you wish to predict deformations for. It can be a PDB (`.pdb`), GROMACS (`.gro`) or mmCIF (`.cif`, `.mmcif`) file; a `.gro` or `.cif` is read as in MemPrO (see `-f` in the MemPrO README) and written as `NAME_input.pdb` in the output folder, which is then used. From a `.gro` only the first frame and the residues MemPrO knows (with any `-res`) are read, so solvent, ions and lipids are left out. The protein can be either atomistic or coarse grained. The code should detect which it is and ignore unknown atom/bead types, however in the case of an error please let me know and send me the file which caused it. It is recommended that the PDB files had no missing atoms as this can cause the predictions to be of lower quality.

-o, --output : This is the name of the output directory. The code will default to a folder called Deformations in the directory where the code is run.

-ni, --iters : Number of minimisation iterations. (Default: 300)

-min, --minimiser : The minimiser: auto, bfgs or lbfgs. bfgs keeps the dense inverse Hessian (memory and time per step grow with the square of the number of membrane segments); lbfgs keeps only the last `-lbfgs_m` steps, so each step is much cheaper and many runs can share a machine or GPU. The predicted deformations agree to within the run-to-run variation of the minimiser. `auto` is bfgs, or lbfgs for a membrane of over 12,500 segments, where bfgs would need over 5 GB. (Default: auto)

-lbfgs_m, --lbfgs_memory : With `-min lbfgs`, the number of past steps kept. (Default: 10)

-ng, --grid_density : The spacing between membrane segments. It is highly recommended to use values above 2 as low values can quickly become very expensive. (Default: 3)

-ncav, --no_cavity_surface : This toggles the use of a more expensive but more accurate surface finder. By default the more expensive algorithm is used but this flag will turn it off.

-itp, --itp_file : Path to a Martini3 forcefield. By default this is the environment variable PATH_TO_MARTINI if set, otherwise the force field bundled with MemPrO

-cut, --cutoff : This is the cutoff for interactions between membrane segments and protein beads. It is not recommended to change this. (Default: 12)

-k1, --k1_const : This scales the strength of membrane-membrane interactions. It is not recommended to change this. (Default: 0.25)

-k2, --k2_const : This scales the potential associated with compression and extension of the membrane. This is not generally required and should not be changed unless you know what you're doing. (Default: 0)

-sm, --smooth : Width (Angstrom, Gaussian sigma) the upper and lower membrane surfaces are smoothed over after minimisation. Each surface is averaged only over the cells where its leaflet has membrane, so the protein does not pull the edge down. This removes steps between neighbouring membrane segments without changing the overall deformation; 0 turns it off. (Default: 5)

-zshift, --zshift : This changes the starting Z position of the protein. (Default: 0)

-mt, --membrane_thickness : This indicates what the undeformed membrane thickness should be in angstroms. (Default: 38)

-dm, --dual_membrane : For a complex spanning two membranes, oriented by MemPrO -dm: the distance between the membrane centres in angstroms, as MemPrO reports it (`Iter-Membrane distance` in `info_rank_1.txt`). MemPrOD models one flat membrane, so each membrane is predicted on its own: the part of the protein within half the membrane's thickness plus 40 A of it is cut out, shifted so that membrane is at z = 0, and predicted with the grid kept in the protein's x,y axes (`-norot`), so both membranes' maps share the input's frame. The membrane at -z (MemPrO's inner membrane) is written to `Inner/`, the one at +z (the outer membrane) to `Outer/`. Build the system with Insane4MemPrO `-ps` (half the distance, in nm), `-def Inner/Membrane_Data/` and `-def_o Outer/Membrane_Data/`; each membrane is deformed and moved by its own `Z_change`, and the protein stays where MemPrO put it. On MacAB-TolC the outer membrane thins around TolC's barrel and the inner membrane deforms only slightly around MacB.

-mt_o, --outer_membrane_thickness : With `-dm`, the undeformed thickness of the membrane at +z in angstroms, e.g. MemPrO's `Outer Membrane Thickness`. (Default: -mt)

-sl, --streamlined : Write a single file of coordinates only: `deformed.pdb` in the output folder, holding the protein followed by the predicted upper and lower surface of each membrane as `DUM` beads (B-factor: how far the surface moved out from (+) or in towards (-) the membrane centre, in angstroms). The input's `REMARK MemPrO` lines, the run command and how far the membrane moved along z are at its head. None of the other outputs are written (maps, contact files, LocData, Membrane_Data, Topology), so a system with the deformations cannot be built from it with Insane4MemPrO `-def`. The deformations are the same as in a normal run.

-notopo, --no_topology : Do not write the Topology folder.

-curv, --curvature : Curvature of the undeformed membrane in 1/angstrom, for a protein oriented by MemPrO `-c`: positive for a dome (the centre of the sphere at -z), negative for a bowl. Two numbers with a comma between are the curvatures along x and y; write these with an equals sign, as in `-curv=-0.016,-0.011`. `auto` reads them from the input MemPrO wrote; 0 is a flat membrane. See [Curved membranes](#curved-membranes). (Default: auto)

-zmax, --max_z_change : The furthest the undeformed membrane may move along z from the input's position, in angstroms. (Default: no limit for a flat membrane, 0 for a curved one)

-norot, --no_rotation : Keep the protein's x,y axes for the grid instead of turning the protein about z to fit the grid to it. Set by `-dm` for each membrane.

-wb, --write_bfactors : Toggles the writing of charge at each membrane segment rather than thinning/thickening.

-enc, --enclosed : How to treat regions the protein encloses in the membrane, where a lipid fits but cannot be reached from outside the protein (the inside of a ring or barrel). auto predicts membrane in a region where the narrowest slice of the hydrophobic core has at least 1 nm<sup>2</sup> free and at least 60% of the residues lining it are hydrophobic (ALA, VAL, LEU, ILE, MET, PHE, TRP, CYS, PRO), the same rule as Insane4MemPrO -enclosed auto, so a lipid-filled ring such as a c-ring is predicted while a water-filled pore is not. lipids predicts membrane in every enclosed region, and empty treats them as protein (the behaviour before this option). Each region found is printed with its free area, lining and the decision. (Default: auto)

-bd, --build_system and -bd_args, --build_arguments : Accepted for compatibility with MemPrO but not yet used; MemPrOD does not currently build a CG system. The files in Membrane_Data can be used with Insane4MemPrO.

-res, --additional_residues : A comma separated list of additional residues present in the input file (eg POPE,POPG)

-res_itp, --additional_residues_itp_file : An itp file containing descriptions of each additional residue added.

-res_cg, --residue_cg_file : A folder containing files called RES.pdb where RES is the name of each additional residue added. RES.pdb should contain coarse graining information, example can be found on the GitHub repo for [CG2AT](https://github.com/owenvickery/cg2at/tree/master/database/fragments/martini_3-0_slipids/non_protein). This is only required for atomistic inputs with additional residues.

## Energy report (experimental)

After the minimisation MemPrOD writes the energy of the predicted membrane to `Energy.txt` (and to the log), against two references with the same grid and constants: the best flat membrane with the protein (moved along z to its lowest energy), and a flat membrane with no protein (`E_none`). All values are in the units of MemPrOD's potential.

* E_def - The total energy of the deformed membrane, split into E_def_interaction (protein-membrane; = E_def_contact + E_def_block), E_def_neighbour (between neighbouring segments, `-k1`) and E_def_thickness (`-k2`).
* E_def_block - The part of the interaction from membrane segments inside the protein. Membrane inside the protein is favourable in the potential, whether or not the protein belongs in a membrane, so it is reported separately.
* E_flat, E_flat_contact, E_flat_block - The same for the best flat membrane, and the height of its centre.
* E_none - A flat membrane with no protein; it does not depend on where the membrane is.
* rel_flat, rel_def - E_flat and E_def relative to E_none; gain - E_def - E_flat, how much the deformation lowered the energy.
* rel_flat_noblock, rel_def_noblock - rel_flat and rel_def without the block term.

rel_def_noblock is the most useful for telling whether a protein belongs in a membrane: the more negative, the better the protein's surface suits the membrane once it is allowed to deform. On a calibration set of 20 transmembrane proteins and 15 soluble proteins (oriented by MemPrO), the membrane proteins gave rel_def_noblock of -1131 or lower and the soluble ones -102 or higher (or positive), so -500 separates them; it also recovered 10 of 16 mechanosensitive channels that MemPrO's flat-membrane score missed. This cutoff is provisional: it was set on a small set with the default `-ng`, `-k1` and `-k2`, and the values scale with the size of the protein's membrane-facing surface.

## An example

MemPrOD is a very simple program to use; here we will go through a quick example. First, download an example integral membrane protein, 4BWZ. We will download it from MemProtMD rather than the Protein Data Bank. Go to [this page](https://memprotmd.bioch.ox.ac.uk/_ref/PDB/4bwz/_sim/4bwz_default_dppc/) and download `4bwz_default_dppc-head-contacts.pdb`, then rename it to `4bwz.pdb`. Create a folder called `MemPrOD_Example` and place `4bwz.pdb` in it. **NOTE: If installing with pip, `mempro` and `MemPrOD` can be used to run the code instead of the full paths shown in the example and tutorials below. In a clone of the repositories, the scripts are `mempro/MemPrO.py` (MemPrO) and `src/memprod/MemPrOD.py` (MemPrOD).**

Before predicting deformations, we first need to orient the protein. If you are unfamiliar with MemPrO, take a look at the [MemPrO tutorials](https://github.com/pstansfeld/MemPrO/blob/main/MemPrO_tutorials.md). We can orient the protein by running the following command in `MemPrOD_Example`.

>python PATH/TO/MemPrO.py -f 4bwz.pdb

This will create a folder called "Orient", with the oriented protein and MemPrO's dummy membrane in "Orient/Rank_1/oriented_rank_1.pdb". MemPrOD leaves the dummy membrane out itself, so we can now run the following command:

>python PATH/TO/MemPrOD.py -f Orient/Rank_1/oriented_rank_1.pdb

This should take under a minute on a typical CPU and will create a folder called "Deformations". Open `protein.pdb` (the protein without the dummy membrane) and `Deformations.pdb` from this folder in PyMOL. We can improve the clarity of the deformations by running the following command in PyMOL:

>spectrum b, red_white_blue,Deformations,minimum=-10,maximum=10

We can compare this with the deformations shown on MemProtMD. The results generally agree, although MemPrOD slightly overpredicts thinning on the lower leaflet.

![Alt text](Tutorial_Pics/Fig1.svg)

## FAQ
There are currently no frequently asked questions. If you do have any questions or encounter errors that you cannot fix please contact me via my email m.parrag@warwick.ac.uk and I will do my best to provide help.




