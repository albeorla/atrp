"""Idea intake package: the loose-coupled door an outside idea generator writes through.

Plain-English purpose: somewhere outside this repo a generator dreams up trading ideas
and writes each one to a small text file. This package reads that file, checks it is a
real mechanism-first idea (it must name who loses money on the other side of the trade
and why that edge does not get competed away, or it is rejected), and locks it into the
Global Trial Registry as an OPEN pre-registration. From that instant the existing
validation gauntlet owns it.

The wall is physical: finsys imports nothing from the generator, calls no model, and
makes no network calls. The only contact point is a file on disk. This keeps idea
generation honest -- the generator can never peek at backtest results to launder a story
into a win (charter sections 4.1, 4.3, 5, and 9; format spec in
docs/idea_generator_design.md).

Stdlib-only by contract (foundation altitude): nothing here imports numpy/pandas/yaml.
"""

from __future__ import annotations
