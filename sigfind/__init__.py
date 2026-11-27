"""sigfind: which PDFs in a folder carry a handwritten signature or initials."""
import warnings

warnings.filterwarnings("ignore", message="IProgress not found")   # tqdm in Jupyter without ipywidgets

from .report import show  # noqa: E402
from .scan import MODES, THRESHOLDS, list_pdfs, scan  # noqa: E402
from .weights import ensure as download_models  # noqa: E402
