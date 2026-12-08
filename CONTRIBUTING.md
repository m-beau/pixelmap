# Contributing to PixelMap

Thank you for your interest in contributing to PixelMap!

## Ways to Contribute

### Bug Reports

Found a bug? Please [open an issue](https://github.com/m-beau/pixelmap/issues) with:

- A clear, descriptive title
- Steps to reproduce the issue
- Expected vs. actual behavior
- Your environment (OS, Python version, browser if using GUI)

### Feature Requests

Have an idea? [Open an issue](https://github.com/m-beau/pixelmap/issues) describing the problem and your proposed solution.

### Pull Requests

For significant changes, please open an issue first to discuss your approach.

1. Fork the repository
2. Create a branch with a descriptive name (e.g., `feature/your-feature-name` or `fix/bug-description`)
3. Make your changes and run tests: `pytest`
4. Push to your fork and open a pull request **to the `dev` branch**

If your change adds something the user sets in the interface (a field, a toggle, a list), add it to the shareable link too, so that a link keeps bringing back the whole state: see *Keeping the link whole* at the top of `pixelmap/utils/url_share.py`.

## Code Style

We use [Ruff](https://github.com/astral-sh/ruff) for linting and formatting. Run `ruff check .` and `ruff format .` before submitting.
