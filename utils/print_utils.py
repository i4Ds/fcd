'''
What can I say, I just love a coloured terminal output ^^
@mervess
'''
import sys
from termcolor import cprint

""" Print error msg.
"""
def f( msg, x_info="" ):
    cprint( f"[F] {msg} {x_info}", 'red' )
    sys.exit( 'Exiting the program.' )

# for regular print, but in blue.
p0 = lambda x: cprint( x, 'blue' )
p = lambda x: cprint( f"[I] {x}", 'blue' )
p2 = lambda x, y: cprint( f"[I] {x}: {y}", 'blue' )

# for debug messages, in green.
d = lambda x: cprint( '[D] {}'.format(x), 'green' )
d2 = lambda x,y: cprint( '[D] {}: {}'.format(x,y), 'green' )

t0 = lambda x: cprint( x, 'magenta' )
t = lambda x, y, z: cprint( f"[{x}] {y}: {z}", 'magenta' )
t2 = lambda x, y: cprint( f"[{x}] {y}", 'magenta' )

w = lambda x: cprint( f"[W] {x}", 'red', 'on_white')

e = lambda x: cprint( f"[E] {x}", 'red', 'on_white')

q = lambda x: cprint( f"[Q] {x}", 'magenta' )
