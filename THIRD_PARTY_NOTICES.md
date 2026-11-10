# Third-party notices

FastFIB is released under the [MIT License](LICENSE). It includes the
following material from other projects, each under its own licence. The
Python and JavaScript packages FastFIB installs as dependencies are not part
of this repository and carry their own licences.

## Muon optimizer

[`fastfib/src/fastfib/optim/_muon_impl.py`](fastfib/src/fastfib/optim/_muon_impl.py)
is adapted from [Muon](https://github.com/KellerJordan/Muon) by Keller Jordan
(`muon.py`): the Newton-Schulz orthogonalisation, the Muon and auxiliary Adam
updates, and the `MuonWithAuxAdam` and `SingleDeviceMuonWithAuxAdam`
optimizers. FastFIB's changes: convolution kernels are reshaped to matrices,
the shared step code is factored into helpers, and type annotations are added.

```text
MIT License

Copyright (c) 2024 Keller Jordan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Noto Emoji microscope icon

[`packaging/linux/fastfib.svg`](packaging/linux/fastfib.svg), the app icon of
the Linux install, is the microscope (U+1F52C) from
[Noto Emoji](https://github.com/googlefonts/noto-emoji), Copyright Google LLC,
licensed under the Apache License, Version 2.0. The licence text is in
[`licenses/Apache-2.0.txt`](licenses/Apache-2.0.txt).
