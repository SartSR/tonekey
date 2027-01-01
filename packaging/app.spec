# PyInstaller recipe for the .app. Run it through build.sh, which writes build/version.txt.
import re
import sysconfig
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path

from llm_translator import APP_NAME

ROOT = Path(SPECPATH).parent
VERSION_FILE = ROOT / "build" / "version.txt"
VERSION = VERSION_FILE.read_text(encoding="utf-8").strip()

# MLX (speech recognition): PyInstaller has no recipe for it and misses the GPU code.
MLX = Path(next(iter(find_spec("mlx").submodule_search_locations)))

REQUIREMENTS = (ROOT / "packaging" / "requirements.txt").read_text(encoding="utf-8")


def license_texts():
    """Licenses of everything in the app, for Contents/Resources/licenses/<package>."""
    for package in re.findall(r"^([a-z0-9-]+)==", REQUIREMENTS, re.MULTILINE):
        for file in metadata.files(package) or ():
            if file.parts[0].endswith(".dist-info") and re.search("licen[sc]e|copying|notice", file.name, re.IGNORECASE):
                yield str(file.locate()), str(Path("licenses", package, *file.parts[1:-1]))
    yield str(Path(sysconfig.get_path("stdlib")) / "LICENSE.txt"), "licenses/python"


analysis = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT)],
    datas=[
        (str(ROOT / "llm_translator" / "ui"), "llm_translator/ui"),
        (str(VERSION_FILE), "llm_translator"),
        (str(ROOT / "LICENSE"), "."),
        (str(MLX / "lib" / "mlx.metallib"), "mlx/lib"),
        *license_texts(),
    ],
    binaries=[(str(library), "mlx/lib") for library in (MLX / "lib").glob("*.dylib")],
    hiddenimports=[
        # Imported by the compiled part of MLX, where PyInstaller cannot see it.
        *(f"mlx.{module.stem}" for module in MLX.glob("_*.py") if module.stem != "__main__"),
    ],
    excludes=["tkinter", "huggingface_hub", "typer"],  # the last two: see requirements.txt
)
# MLX looks for the GPU code next to its library, and PyInstaller links the library to the top folder.
analysis.datas.append(("mlx.metallib", "mlx/lib/mlx.metallib", "SYMLINK"))
exe = EXE(PYZ(analysis.pure), analysis.scripts, exclude_binaries=True, name=APP_NAME, console=False)
files = COLLECT(exe, analysis.binaries, analysis.datas, name=APP_NAME)
app = BUNDLE(
    files,
    name=f"{APP_NAME}.app",
    icon=str(ROOT / "packaging" / "icon.icns"),
    bundle_identifier="io.github.sartsr.tonekey",
    info_plist={
        # macOS accepts only numbers here; the full version is in version.txt.
        "CFBundleShortVersionString": VERSION.partition("-")[0],
        "CFBundleVersion": VERSION.partition("-")[0],
        "LSApplicationCategoryType": "public.app-category.productivity",
        "NSHighResolutionCapable": True,
        "NSMicrophoneUsageDescription": (
            "Tonekey turns your speech into text on this Mac. The sound is not saved or sent anywhere."
        ),
    },
)
