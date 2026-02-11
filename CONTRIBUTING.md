# Contributing to SmartSearch

First off, thank you for considering contributing to SmartSearch! It's people like you that make SmartSearch such a great tool.

## Code of Conduct

This project and everyone participating in it is governed by respect, professionalism, and collaboration.

## How Can I Contribute?

### Reporting Bugs

Before creating bug reports, please check the existing issues to avoid duplicates. When you create a bug report, include as many details as possible:

- **Use a clear and descriptive title**
- **Describe the exact steps to reproduce the problem**
- **Provide specific examples**
- **Describe the behavior you observed**
- **Explain the behavior you expected**
- **Include your environment details** (OS, Python version, etc.)

### Suggesting Enhancements

Enhancement suggestions are tracked as GitHub issues. When creating an enhancement suggestion:

- **Use a clear and descriptive title**
- **Provide a step-by-step description**
- **Explain why this enhancement would be useful**
- **List any alternative solutions you've considered**

### Pull Requests

1. Fork the repo and create your branch from `main`
2. If you've added code that should be tested, add tests
3. Ensure the test suite passes
4. Make sure your code follows the existing code style
5. Write a clear commit message

## Development Setup

```bash
# Clone your fork
git clone https://github.com/your-username/smartsearch-ecommerce.git
cd smartsearch-ecommerce

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install in development mode
pip install -e ".[dev]"

# Run tests
pytest tests/ -v
```

## Code Style

- We use `black` for code formatting
- We use `flake8` for linting
- Maximum line length: 100 characters
- Use type hints where possible

```bash
# Format code
black src/ tests/

# Check linting
flake8 src/ tests/ --max-line-length=100
```

## Testing

All new features should include tests. We use pytest.

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/test_word2vec.py -v
```

## Commit Messages

- Use the present tense ("Add feature" not "Added feature")
- Use the imperative mood ("Move cursor to..." not "Moves cursor to...")
- Limit the first line to 72 characters
- Reference issues and pull requests after the first line

Examples:
```
Add support for FastText embeddings

Fixes #123

- Implement character n-gram extraction
- Add FastText training option
- Update documentation
```

## Documentation

- Update README.md if you change functionality
- Add docstrings to all public functions and classes
- Update docs/ if you add new features
- Include examples in docstrings

## Questions?

Feel free to open an issue with the label "question" if you need help!

Thank you! 🎉
