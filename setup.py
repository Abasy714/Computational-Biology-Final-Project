from setuptools import Extension, setup

# Keep NumPy available if the extension cannot build.
setup(ext_modules=[Extension("_simd", sources=["src/_simd.c"], optional=True)])
