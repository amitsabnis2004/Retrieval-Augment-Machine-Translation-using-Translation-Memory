import os

# faiss and torch each bundle an OpenMP runtime; loading both aborts on Windows without this.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
