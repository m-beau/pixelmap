"""Atlases that ship with PixelMap.

Every other atlas PixelMap offers comes from BrainGlobe's public registry and
is downloaded by ``brainglobe-atlasapi`` into ``~/.brainglobe``.  The atlases
registered here are not in that registry.  Their files are part of this
package, next to this module, in BrainGlobe's own v3 layout::

    extra_atlases/
        brainglobe-atlasapi/
            atlases/<name>/<version>/manifest.json
            annotation-sets/<name>-annotation/<version>/annotations_compressed.ome.zarr/…
            annotation-sets/<name>-annotation/<version>/hemispheres.ome.zarr/…
            terminologies/<name>-terminology/<version>/terminology.csv
            templates/<template>/<version>/template.ome.zarr/…   (description only)
            coordinate-spaces/<space>/<version>/manifest.json

So there is nothing to download or install: wherever PixelMap is (a checkout,
a pip install, the Docker image) the atlases are too, and
``BrainGlobeAtlas(name, brainglobe_dir=ATLAS_DIR, check_latest=False)`` opens
them in place, with no network call.  :func:`pixelmap.anatomy.atlas.get_atlas`
does exactly that for the names registered here, and never asks BrainGlobe's
bucket for them (it would answer "not a valid atlas name").

Their reference entries (bregma, squish, tilt) are with every other atlas's, in
:data:`pixelmap.anatomy.atlas._ATLAS_REFERENCE`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from brainglobe_atlasapi.descriptors import V3_ATLAS_ROOTDIR

#: The folder BrainGlobe is pointed at to open these atlases: this package.
#: It plays the role ``~/.brainglobe`` plays for BrainGlobe's own atlases.
ATLAS_DIR = Path(__file__).resolve().parent

#: The folder inside it that holds the atlas tree (BrainGlobe's own name).
_TREE = "brainglobe-atlasapi"


class ExtraAtlasError(RuntimeError):
    """One of the atlases that ship with PixelMap cannot be opened.

    The message is written for the person at the keyboard: the GUI shows it as
    a notification, without a traceback.
    """


@dataclass(frozen=True)
class ExtraAtlas:
    """One atlas that ships with PixelMap."""

    name: str
    version: str  # dotted, as in the atlas manifest ("1.0")
    description: str = ""
    citation: str = ""

    @property
    def version_dir(self) -> str:
        """The version as BrainGlobe spells it on disk (``1_0``)."""
        return self.version.replace(".", "_")


_BEAU2026_CITATION = (
    "Beau M (2026), unpublished. Template and frame: Waxholm Space atlas of the "
    "Sprague Dawley rat brain (Papp EA et al. 2014, NeuroImage 97:374; Kleven H "
    "et al. 2023, Nat Methods 20:1822, "
    "https://doi.org/10.1038/s41592-023-02034-3), CC BY-SA 4.0."
)

#: The registry, in the order the atlas selector lists them.
EXTRA_ATLASES: dict[str, ExtraAtlas] = {
    atlas.name: atlas
    for atlas in (
        ExtraAtlas(
            name="rat_waxholm_enhanced_Beau2026",
            version="1.0",
            description=(
                "Enhanced parcellation of the rat brain on a mirror-symmetric "
                "version of the Waxholm Space MRI template (39 um): the regions "
                "of the Waxholm atlas with finer subdivisions inside them, "
                "cerebellar lobules, cerebellar, hippocampal and olfactory "
                "layers. Layer x region nodes (ids >= 4000, for example 5Cb-Mol, "
                "CA1-Py) are children of their region. Unpublished; a "
                "description will follow in a later publication."
            ),
            citation=_BEAU2026_CITATION,
        ),
        ExtraAtlas(
            name="rat_waxholm_enhanced_warped_Beau2026",
            version="1.0",
            description=(
                "The parcellation of rat_waxholm_enhanced_Beau2026 resampled "
                "onto a regular grid of the flat-skull stereotaxic frame of the "
                "rat (39 um): the axes are antero-posterior, dorso-ventral and "
                "medio-lateral distances from bregma in millimetres, the "
                "horizontal plane passes through bregma and lambda, and bregma "
                "is a fixed voxel (see the key 'bregma'). Same structures and "
                "ids as rat_waxholm_enhanced_Beau2026; the brain's shape is that "
                "of the stereotaxic frame, not of the MRI template. Unpublished; "
                "a description will follow in a later publication."
            ),
            citation=_BEAU2026_CITATION,
        ),
    )
}


def is_extra(name: str) -> bool:
    """True if ``name`` is one of the atlases that ship with PixelMap."""
    return str(name) in EXTRA_ATLASES


def manifest_path(name: str) -> Path:
    """Where the manifest of ``name`` is in this package."""
    entry = EXTRA_ATLASES[str(name)]
    return ATLAS_DIR / _TREE / V3_ATLAS_ROOTDIR / entry.name / entry.version_dir / "manifest.json"


def is_present(name: str) -> bool:
    """True if the files of ``name`` are in this package.

    They always are in a normal install.  The check exists so that a copy of
    PixelMap made without its data files hides the atlas and says why, rather
    than sending BrainGlobe to look for it.  One ``stat``: safe on the GUI's
    event loop.
    """
    return is_extra(name) and manifest_path(name).is_file()


def available() -> list[str]:
    """The registered atlases whose files are present: what the selector offers."""
    return [name for name in EXTRA_ATLASES if is_present(name)]


def missing_message(name: str) -> str:
    """What to tell the user when a registered atlas has no files."""
    return (
        f"'{name}' ships with PixelMap, but its files are missing from this "
        f"installation ({ATLAS_DIR / _TREE}). Reinstall PixelMap."
    )
