"""Reusable Nano quant verification harness.

Core code fetches Hugging Face headers and tensor slices, compares dequantized
weights with the official checkpoint, and runs one dense-MLP forward. Each
quant format supplies a small adapter.
"""
