.PHONY: install uninstall clean

install:
	pip3 install . -r requirements.txt

uninstall:
	pip3 uninstall piecewise-functions

clean:
	rm -r build piecewise_functions.egg-info
