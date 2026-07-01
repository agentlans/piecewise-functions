from setuptools import setup

setup(name='piecewise-functions',
      version='0.0.1',
      description='Operations for evaluating and combining constant and linear piecewise functions',
      author='Alan Tseng',
      packages=['piecewise_functions'],
      extras_require={"plot": ["matplotlib"]},
      license='MIT',
      )
