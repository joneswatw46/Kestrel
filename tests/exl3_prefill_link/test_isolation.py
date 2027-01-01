"""Run the CPU link fixtures with a competing CUDA header and private OpenSSL paths."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    cmake, ctest, generator, compiler, simdjson, include, crypto = sys.argv[1:]
    fixture = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
        build = Path(tmp)
        headers = build / "include"
        library = build / Path(crypto).name
        headers.symlink_to(include, target_is_directory=True)
        library.symlink_to(crypto)

        # -D flags alone need not propagate to a fresh CMake cache. Model a
        # build environment that also initializes the nested compiler flags.
        flags = f'-I"{fixture / "outer"}"'
        env = dict(os.environ, CXXFLAGS=flags, CFLAGS=flags, CUDAFLAGS=flags)
        subprocess.run([
            cmake, "-S", fixture.parents[1], "-B", build, "-G", generator,
            f"-DCMAKE_CXX_COMPILER={compiler}", f"-Dsimdjson_DIR={simdjson}",
            f"-DOPENSSL_INCLUDE_DIR={headers}", f"-DOPENSSL_CRYPTO_LIBRARY={library}",
            f"-DCMAKE_CXX_FLAGS={flags}", f"-DCMAKE_C_FLAGS={flags}", f"-DCMAKE_CUDA_FLAGS={flags}",
        ], env=env, check=True)
        subprocess.run([
            ctest, "--test-dir", build, "--output-on-failure", "--no-tests=error",
            "-R", "^(exl3-prefill-link|cublas-targets)-(OFF|ON)$",
        ], env=env, check=True)

        # System OpenSSL can mask a missing path even when the build succeeds.
        for name in ("exl3-prefill-link", "cublas-targets"):
            for mode in ("OFF", "ON"):
                cache = build / f"{name}-{mode}" / "CMakeCache.txt"
                entries = cache.read_text().splitlines()
                for setting in (f"OPENSSL_INCLUDE_DIR:PATH={headers}", f"OPENSSL_CRYPTO_LIBRARY:FILEPATH={library}"):
                    if setting not in entries:
                        sys.exit(f"{cache} did not inherit {setting}")


if __name__ == "__main__":
    main()
