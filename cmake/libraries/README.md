# Shared libraries

Each pricing generator links the units it uses. You can build one contract without compiling every product in the catalogue.

## In this folder

- [Runtime.cmake](Runtime.cmake) builds dataset validation, parameter sampling, file I/O and implied volatility inversion.
- [Pricing.cmake](Pricing.cmake) defines data loaders, simulation and pricing units, and the dependencies of each launcher.

[Build instructions](../)
