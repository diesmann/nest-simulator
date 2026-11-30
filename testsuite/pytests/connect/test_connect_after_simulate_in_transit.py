# -*- coding: utf-8 -*-
#
# test_connect_after_simulate_in_transit.py
#
# This file is part of NEST.
#
# Copyright (C) 2004 The NEST Initiative
#
# NEST is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 2 of the License, or
# (at your option) any later version.
#
# NEST is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with NEST.  If not, see <http://www.gnu.org/licenses/>.

"""
Spikes in transit across a change of connectivity between two ``Simulate()`` calls.

The spikes of the last time slice of a ``Simulate()`` call are delivered at the beginning of the next call. A
``Connect()`` or ``Disconnect()`` in between must not change where these spikes go (#3489). The tests compare
compressed and uncompressed spike delivery; each MPI process compares the spikes it records.
"""

import nest
import numpy as np
import pytest

pytestmark = pytest.mark.skipif_missing_threads


def recorded(sr):
    ev = sr.events
    order = np.lexsort((ev["senders"], ev["times"]))
    return list(zip(ev["times"][order], ev["senders"][order]))


def parrot_case(compressed):
    """
    p_a spikes at 9.5 ms, in the last slice of the first Simulate(), and is connected to p_t only. The new
    connection p_new -> p_x has a smaller source node ID than p_a and shifts the compressed indices.
    """

    nest.ResetKernel()
    nest.use_compressed_spikes = compressed
    p_new, p_a, p_t, p_x = nest.Create("parrot_neuron", 4)
    sg = nest.Create("spike_generator", params={"spike_times": [8.5]})
    sr = nest.Create("spike_recorder")
    nest.Connect(sg, p_a, syn_spec={"delay": 1.0})
    nest.Connect(p_a, p_t, syn_spec={"delay": 1.0})
    nest.Connect(p_a + p_t + p_x, sr)
    nest.Simulate(10.0)
    nest.Connect(p_new, p_x, syn_spec={"delay": 1.0})
    nest.Simulate(5.0)
    return recorded(sr), (p_a.global_id, p_t.global_id)


def network_case(compressed, disconnect, rs):
    nest.ResetKernel()
    nest.set(local_num_threads=2, rng_seed=rs, use_compressed_spikes=compressed)
    nest.CopyModel("static_synapse", "syn_new", {"weight": -20.0, "delay": 1.0})
    n_ex, n_in = 80, 20
    neurons = nest.Create("iaf_psc_exp", n_ex + n_in, params={"I_e": 300.0})
    neurons.V_m = nest.random.uniform(-70.0, -55.0)
    noise = nest.Create("poisson_generator", params={"rate": 8000.0})
    sr = nest.Create("spike_recorder")
    nest.Connect(noise, neurons, syn_spec={"weight": 15.0, "delay": 1.0})
    nest.Connect(neurons[:n_ex], neurons, {"rule": "fixed_indegree", "indegree": 20}, {"weight": 10.0, "delay": 1.0})
    nest.Connect(neurons[n_ex:], neurons, {"rule": "fixed_indegree", "indegree": 10}, {"weight": -40.0, "delay": 1.0})
    nest.Connect(neurons, sr)
    nest.Simulate(100.0)
    nest.Connect(neurons[n_ex:], neurons[:n_ex], {"rule": "pairwise_bernoulli", "p": 0.2}, {"synapse_model": "syn_new"})
    if disconnect:
        # The new connections are not yet sorted; Disconnect() must find them. The order of GetConnections() depends
        # on the order in which the threads finish, so the choice depends on the pair only. Modulo 3 disconnects
        # some, not all, of the connections of a source on a thread, whatever the number of virtual processes.
        for conn in nest.GetConnections(synapse_model="syn_new"):
            if (conn.source + conn.target) % 3 == 0:
                conn.disconnect()
    nest.Simulate(100.0)
    return recorded(sr)


def disabled_run_case(compressed, case):
    """
    Source a reaches t1, t2, t3 through consecutive entries of the source table; b precedes a in case "first".
    A connection disabled before the next update of the connection infrastructure must not cut off the following
    connections of the same source: "middle" disables a -> t2, "first" and "rebuilt" disable a -> t1, "rebuilt"
    after a Simulate() and before a Connect() that forces the next update.
    """

    nest.ResetKernel()
    nest.use_compressed_spikes = compressed
    a, b = nest.Create("parrot_neuron", 2)
    t1, t2, t3 = nest.Create("parrot_neuron", 3)
    sg = nest.Create("spike_generator", params={"spike_times": [1.0, 12.0]})
    sr = nest.Create("spike_recorder")
    nest.Connect(sg, a + b)
    nest.Connect(t1 + t2 + t3, sr)
    if case != "middle":
        nest.Connect(b, t3)
    nest.Connect(a, t1 + t2 if case != "middle" else t1 + t2 + t3)
    if case == "rebuilt":
        nest.Simulate(10.0)
    nest.GetConnections(source=a, target=t2 if case == "middle" else t1).disconnect()
    if case == "rebuilt":
        nest.Connect(b, t1)
    nest.Simulate(20.0)
    return recorded(sr)


@pytest.mark.parametrize("case", ["middle", "first", "rebuilt"])
def test_disabled_connection_keeps_following_connections_of_source(case):
    spikes = {c: disabled_run_case(c, case) for c in (False, True)}
    assert spikes[True] == spikes[False]
    if nest.NumProcesses() == 1:
        # a and b spike twice; t1, t2, t3 have the node IDs 3, 4, 5
        expected = {"middle": [3, 3, 5, 5], "first": [4, 4, 5, 5], "rebuilt": [3, 3, 4, 4, 5, 5]}[case]
        assert sorted(s for _, s in spikes[False]) == expected


def test_parrot_spike_in_transit_reaches_original_target():
    spikes = {c: parrot_case(c) for c in (False, True)}
    assert spikes[True] == spikes[False]
    events, (p_a, p_t) = spikes[True]
    if nest.NumProcesses() == 1:
        assert events == [(9.5, p_a), (10.5, p_t)]


@pytest.mark.parametrize("rs", range(11, 31, 3))
@pytest.mark.parametrize("disconnect", [False, True])
def test_network_compressed_equals_uncompressed(disconnect, rs):
    assert network_case(True, disconnect, rs) == network_case(False, disconnect, rs)
