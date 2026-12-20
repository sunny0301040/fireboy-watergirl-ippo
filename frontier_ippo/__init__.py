"""Pure IPPO continuation that also starts episodes from states the agents reached earlier (frontier starts).

The game replays deterministically from a fresh episode, so a reached state is stored as the joint action string
that led to it and is restored by replaying that string. No demonstrations are used: every start comes from the
policy's own training episodes. See README.md.
"""
