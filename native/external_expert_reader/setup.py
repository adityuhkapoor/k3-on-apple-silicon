from mlx import extension
from setuptools import setup


if __name__ == "__main__":
    setup(
        name="external_expert_reader",
        version="0.1.0",
        description="Exact pread into external MLX arrays for K3 expert records",
        ext_modules=[
            extension.CMakeExtension(
                "external_expert_reader._external_expert_reader"
            )
        ],
        cmdclass={"build_ext": extension.CMakeBuild},
        packages=["external_expert_reader"],
        package_data={"external_expert_reader": ["*.so", "*.dylib"]},
        zip_safe=False,
        python_requires=">=3.10",
    )
