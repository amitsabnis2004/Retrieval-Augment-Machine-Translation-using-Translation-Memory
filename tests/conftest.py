import os

# faiss and torch each ship an OpenMP runtime; loading both in one pytest process
# aborts on Windows without this. src/data/build.py sets it too, before importing either.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
