# Checks to run before every commit. `make check` runs them all, and any warning counts as an error.
#
#   fmt     the code is formatted with rustfmt
#   ascii   comments, Markdown and manual pages hold ASCII characters only (COMMENTING.md)
#   man     the manual pages have no formatting mistakes (skipped, and said so, where groff is not installed)
#   clippy  clippy and the crate's lints (see [lints] in Cargo.toml) pass
#   doc     the docs build, with no broken links and no missing docs
#   test    the tests pass
#
# `make install` copies the program, its short names, the manual pages and the completions for bash, zsh and fish to PREFIX,
# which is ~/.local unless given: `sudo make install PREFIX=/usr/local`.

.PHONY: check fmt ascii man clippy doc test build install

check: fmt ascii man clippy doc test

fmt:
	cargo fmt --all -- --check

# A non-ASCII byte after a comment marker on a line of source, or anywhere in a Markdown file or a manual page, is
# refused: the lines are printed. String literals and data files are not looked at (COMMENTING.md, "ASCII only").
ascii:
	@! git ls-files '*.rs' | LC_ALL=C xargs grep -n '//.*[^[:print:][:space:]]' /dev/null
	@! git ls-files '*.sh' '*.yml' '*.toml' Makefile | LC_ALL=C xargs grep -n '#.*[^[:print:][:space:]]' /dev/null
	@! git ls-files '*.md' 'man/*' | LC_ALL=C xargs grep -n '[^[:print:][:space:]]' /dev/null

# groff prints a warning and still succeeds, so anything it says is a failure.
man:
	@if ! command -v groff > /dev/null; then echo "man: groff is not installed; the manual pages were not checked"; \
	else said=$$(for page in man/tenskit*; do groff -ww -man -Tascii $$page 2>&1 > /dev/null; done); \
	if [ -n "$$said" ]; then echo "$$said"; exit 1; fi; fi

clippy:
	cargo clippy --all-targets -- -D warnings

doc:
	RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items

test:
	cargo test

PREFIX ?= $(HOME)/.local
BUILT = $(or $(CARGO_TARGET_DIR),target)/release/tenskit
BASH = $(PREFIX)/share/bash-completion/completions
ZSH = $(PREFIX)/share/zsh/site-functions
FISH = $(PREFIX)/share/fish/vendor_completions.d

build:
	cargo build --release --locked

# It does not build: root, who may have no Rust, only copies what `make build` made.
install:
	@test -x $(BUILT) || { echo "there is no $(BUILT) yet: run \"make build\" first"; exit 1; }
	install -d $(PREFIX)/bin $(BASH) $(ZSH) $(FISH) $(addprefix $(PREFIX)/share/man/man,1 5 7)
	install -m 755 $(BUILT) $(PREFIX)/bin/tenskit
	for name in tenscheck tensdiff tensinfo tensls; do ln -sf tenskit $(PREFIX)/bin/$$name; done
	for n in 1 5 7; do install -m 644 man/*.$$n $(PREFIX)/share/man/man$$n; done
	$(BUILT) completions bash > $(BASH)/tenskit
	$(BUILT) completions zsh > $(ZSH)/_tenskit
	$(BUILT) completions fish > $(FISH)/tenskit.fish
