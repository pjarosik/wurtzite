import setuptools

version_namespace = {}
with open("wurtzite/version.py") as f:
    exec(f.read(), version_namespace)


setuptools.setup(
    name="wurtzite",
    version=version_namespace["__version__"],
    author="Piotr Jarosik",
    author_email="pjarosik@ippt.pan.pl",
    packages=setuptools.find_packages(exclude=["tests"]),
    # The browser side of wurtzite.view.
    package_data={"wurtzite.view": ["static/*", "static/vendor/*", "electron/*", "README.md"]},
    # `wurtzite` starts the visual editor (the same as python -m wurtzite).
    entry_points={"console_scripts": ["wurtzite=wurtzite.view.__main__:main"]},
    classifiers=[
        "Development Status :: 1 - Planning",

        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",

        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
    ],
    install_requires=[
        "numpy",
        "scipy>=1.8",
        "matplotlib",
    ],
    extras_require={
        # The window of the editor (`wurtzite`): pywebview with an embedded web
        # engine -- WebView2 on Windows, WebKit on macOS, Qt WebEngine on
        # Linux. Without it the editor opens in the browser.
        "gui": [
            "pywebview>=5",
            "qtpy>=2; sys_platform == 'linux'",
            "PyQt5>=5.15; sys_platform == 'linux'",
            "PyQtWebEngine>=5.15; sys_platform == 'linux'",
        ],
    },
    python_requires=">=3.8"
)
