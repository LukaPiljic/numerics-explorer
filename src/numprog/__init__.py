"""numprog: from-scratch implementations of core numerical algorithms.

The code follows the course: one package per part, and in it one package per
chapter, named after the chapter's notebook. A chapter's package holds the
modules that chapter introduces; later chapters import them from there.

    part1         Part 1 · Foundations (chapters 1-8)
        ch01_floating_point ... ch08_hardware

The parts that build on Part 1 continue in the follow-up project, Numerics
Simulator (PDEs, parallel machines; numprog.chapters.FURTHER_URL), and in a
later one (uncertainty and learning, inverse problems).

Import a module from its chapter, for example::

    from numprog.part1.ch06_iterative_methods import iterative as it

``help(numprog.part1)`` lists the chapters,
``help(numprog.part1.ch08_hardware)`` the modules of one chapter, and
``numprog info 8`` prints the modules, tests and notebook of chapter 8.

Next to the part, at the top level:

    viz           shared plotting helpers and the color roles
    exercises     generated practice exercises and printable worksheets
    chapters      the table of contents (chapter -> notebook, modules, tests)
    cli           the ``numprog`` command (list, info, open, test, worksheet)

The notebooks in ``notebooks/part1/`` only import from this package.
"""

__version__ = "0.6.0"
