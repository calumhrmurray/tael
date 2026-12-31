"""Block shapepipe from ever being imported during standalone tests."""

import sys


class _BlockShapePipe:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "shapepipe" or fullname.startswith("shapepipe."):
            raise ImportError(f"Blocked shapepipe import in standalone test: {fullname}")
        return None


sys.meta_path.insert(0, _BlockShapePipe())
