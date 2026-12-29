/*
 *  event_delivery_manager.cpp
 *
 *  This file is part of NEST.
 *
 *  Copyright (C) 2004 The NEST Initiative
 *
 *  NEST is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 2 of the License, or
 *  (at your option) any later version.
 *
 *  NEST is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with NEST.  If not, see <http://www.gnu.org/licenses/>.
 *
 */

#include "event_delivery_manager.h"

// C++ includes:
#include <algorithm>  // count_if, rotate, ranges::find, ranges::upper_bound, min
#include <bit>        // countr_zero
#include <climits>    // LONG_MIN, LONG_MAX
#include <numeric>    // accumulate
#include <thread>     // this_thread::yield

#if defined( __x86_64__ ) or defined( _M_X64 )
#include <immintrin.h>  // _mm_pause
#endif

// Includes from nestkernel:
#include "connection_manager.h"
#include "connection_manager_impl.h"
#include "event_delivery_manager_impl.h"
#include "kernel_manager.h"
#include "mpi_manager_impl.h"
#include "send_buffer_position.h"
#include "source.h"
#include "stopwatch_impl.h"
#include "vp_manager.h"
#include "vp_manager_impl.h"


namespace nest
{


EventDeliveryManager::EventDeliveryManager()
  : off_grid_spiking_( false )
  , collocation_groups_( 1 )
  , group_buffers_()
  , groups_collocated_()
  , direct_spike_delivery_( false )
  , spike_delivery_prefetch_( false )
  , moduli_()
  , slice_moduli_()
  , num_moduli_( 0 )
  , offsets_()
  , slice_moduli_period_( 1 )
  , emitted_spikes_register_()
  , off_grid_emitted_spikes_register_()
  , send_buffer_secondary_events_()
  , recv_buffer_secondary_events_()
  , local_spike_counter_()
  , send_buffer_spike_data_()
  , recv_buffer_spike_data_()
  , send_buffer_off_grid_spike_data_()
  , recv_buffer_off_grid_spike_data_()
  , send_buffer_target_data_()
  , recv_buffer_target_data_()
  , buffer_size_target_data_has_changed_( false )
  , global_max_spikes_per_rank_( 0 )
  , send_recv_buffer_shrink_limit_( 0.2 )
  , send_recv_buffer_shrink_spare_( 0.1 )
  , send_recv_buffer_grow_extra_( 0.5 )
  , send_recv_buffer_resize_log_()
  , gather_completed_checker_()
  , deferred_spike_delivery_( false )
  , deferred_delivery_active_( false )
{
}

EventDeliveryManager::~EventDeliveryManager()
{
}

void
EventDeliveryManager::initialize( const bool adjust_number_of_threads_or_rng_only )
{
  if ( not adjust_number_of_threads_or_rng_only )
  {
    init_moduli();
    reset_timers_for_preparation();
    reset_timers_for_dynamics();

    // Ensures that ResetKernel resets off_grid_spiking_
    off_grid_spiking_ = false;
    collocation_groups_ = 1;
    direct_spike_delivery_ = false;
    deferred_spike_delivery_ = false;
    spike_delivery_prefetch_ = false;
    buffer_size_target_data_has_changed_ = false;
    send_recv_buffer_shrink_limit_ = 0.2;
    send_recv_buffer_shrink_spare_ = 0.1;
    send_recv_buffer_grow_extra_ = 0.5;
    send_recv_buffer_resize_log_.clear();
  }

  const size_t num_threads = kernel().vp_manager.get_num_threads();

  local_spike_counter_.resize( num_threads, 0 );
  deferred_.clear();
  deferred_.resize( num_threads );
  deferred_delivery_active_ = false;
  reset_counters();
  emitted_spikes_register_.resize( num_threads );
  off_grid_emitted_spikes_register_.resize( num_threads );
  gather_completed_checker_.initialize( num_threads, false );

#pragma omp parallel
  {
    const size_t tid = kernel().vp_manager.get_thread_id();

    if ( not emitted_spikes_register_[ tid ] )
    {
      emitted_spikes_register_[ tid ] = new std::vector< SpikeDataWithRank >();
    }

    if ( not off_grid_emitted_spikes_register_[ tid ] )
    {
      off_grid_emitted_spikes_register_[ tid ] = new std::vector< OffGridSpikeDataWithRank >();
    }
  }  // of omp parallel
}

void
EventDeliveryManager::finalize( const bool )
{
  // clear the spike buffers
  for ( auto& vec_spikedata_ptr : emitted_spikes_register_ )
  {
    delete vec_spikedata_ptr;
  }
  emitted_spikes_register_.clear();  // remove stale pointers

  for ( auto& vec_spikedata_ptr : off_grid_emitted_spikes_register_ )
  {
    delete vec_spikedata_ptr;
  }
  off_grid_emitted_spikes_register_.clear();

  send_buffer_secondary_events_.clear();
  recv_buffer_secondary_events_.clear();
  send_buffer_spike_data_.clear();
  recv_buffer_spike_data_.clear();
  send_buffer_off_grid_spike_data_.clear();
  recv_buffer_off_grid_spike_data_.clear();
}


void
EventDeliveryManager::set_status( const Dictionary& dict )
{
  dict.update_value( names::off_grid_spiking, off_grid_spiking_ );
  dict.update_value( names::direct_spike_delivery, direct_spike_delivery_ );
  dict.update_value( names::deferred_spike_delivery, deferred_spike_delivery_ );

  long groups = collocation_groups_;
  if ( dict.update_value( names::collocation_groups, groups ) )
  {
    if ( groups < 1 )
    {
      throw BadProperty( "collocation_groups >= 1 required." );
    }
    if ( static_cast< size_t >( groups ) != collocation_groups_
      and ( kernel().simulation_manager.has_been_prepared()
        or kernel().simulation_manager.get_slice_origin().get_steps() > 0 ) )
    {
      // Spikes that are still in the group buffers or in the receive buffers would be lost. After Prepare, the group
      // buffers are allocated for the old number of groups, so a change would not take effect.
      throw BadProperty( "collocation_groups can only be changed before the first call of Prepare or Simulate." );
    }
    collocation_groups_ = groups;
  }

  dict.update_value( names::spike_delivery_prefetch, spike_delivery_prefetch_ );

  double bsl = send_recv_buffer_shrink_limit_;
  if ( dict.update_value( names::spike_buffer_shrink_limit, bsl ) )
  {
    if ( bsl < 0 )
    {
      throw BadProperty( "buffer_shrink_limit >= 0 required." );
    }
    send_recv_buffer_shrink_limit_ = bsl;
  }

  double bss = send_recv_buffer_shrink_spare_;
  if ( dict.update_value( names::spike_buffer_shrink_spare, bss ) )
  {
    if ( bss < 0 or bss > 1 )
    {
      throw BadProperty( "0 <= buffer_shrink_spare <= 1 required." );
    }
    send_recv_buffer_shrink_spare_ = bss;
  }

  double bge = send_recv_buffer_grow_extra_;
  if ( dict.update_value( names::spike_buffer_grow_extra, bge ) )
  {
    if ( bge < 0 )
    {
      throw BadProperty( "buffer_grow_extra >= 0 required." );
    }
    send_recv_buffer_grow_extra_ = bge;
  }
}

void
EventDeliveryManager::get_status( Dictionary& dict )
{
  dict[ names::off_grid_spiking ] = off_grid_spiking_;
  dict[ names::collocation_groups ] = static_cast< long >( collocation_groups_ );
  dict[ names::direct_spike_delivery ] = direct_spike_delivery_;
  dict[ names::deferred_spike_delivery ] = deferred_spike_delivery_;
  dict[ names::deferred_spike_delivery_threads ] = static_cast< long >(
    std::count_if( deferred_.begin(), deferred_.end(), []( const DeferredThread_& dt ) { return dt.active_; } ) );
  dict[ names::spike_delivery_prefetch ] = spike_delivery_prefetch_;
  dict[ names::local_spike_counter ] = std::accumulate( local_spike_counter_.begin(), local_spike_counter_.end(), 0 );
  dict[ names::spike_buffer_shrink_limit ] = send_recv_buffer_shrink_limit_;
  dict[ names::spike_buffer_shrink_spare ] = send_recv_buffer_shrink_spare_;
  dict[ names::spike_buffer_grow_extra ] = send_recv_buffer_grow_extra_;

  Dictionary log_events;
  send_recv_buffer_resize_log_.to_dict( log_events );
  dict[ names::spike_buffer_resize_log ] = log_events;

  sw_collocate_spike_data_.get_status( dict, names::time_collocate_spike_data, names::time_collocate_spike_data_cpu );
  sw_communicate_spike_data_.get_status(
    dict, names::time_communicate_spike_data, names::time_communicate_spike_data_cpu );
  sw_communicate_target_data_.get_status(
    dict, names::time_communicate_target_data, names::time_communicate_target_data_cpu );
}

void
EventDeliveryManager::resize_send_recv_buffers_target_data()
{
  // compute send receive counts and allocate memory for buffers
  send_buffer_target_data_.resize( kernel().mpi_manager.get_buffer_size_target_data() );
  recv_buffer_target_data_.resize( kernel().mpi_manager.get_buffer_size_target_data() );
}

void
EventDeliveryManager::resize_send_recv_buffers_spike_data_()
{
  if ( kernel().mpi_manager.get_buffer_size_spike_data() > send_buffer_spike_data_.size() )
  {
    send_buffer_spike_data_.resize( kernel().mpi_manager.get_buffer_size_spike_data() );
    SpikeData nothing_received;
    nothing_received.set_invalid_marker();
    recv_buffer_spike_data_.resize( kernel().mpi_manager.get_buffer_size_spike_data(), nothing_received );
    send_buffer_off_grid_spike_data_.resize( kernel().mpi_manager.get_buffer_size_spike_data() );
    // read before the first exchange if the first neuron with precise spike times is created after a simulation
    OffGridSpikeData nothing_received_off_grid;
    nothing_received_off_grid.set_invalid_marker();
    recv_buffer_off_grid_spike_data_.resize(
      kernel().mpi_manager.get_buffer_size_spike_data(), nothing_received_off_grid );
  }
}

void
EventDeliveryManager::configure_spike_data_buffers()
{
  assert( kernel().connection_manager.get_min_delay() != 0 );

  configure_spike_register();

  // buffers for the collocation by several threads (allocated here, not in the parallel region)
  // collocation_group_begin_() ends the last group at the number of spike registers
  const size_t num_threads = kernel().vp_manager.get_num_threads();
  assert( emitted_spikes_register_.size() == num_threads );
  // groups of consecutive threads, aligned with the NUMA nodes of the threads
  const std::vector< size_t > bounds = kernel().vp_manager.get_thread_blocks( collocation_groups_ );
  // the groups are constructed in place: they hold atomics and cannot be copied
  group_buffers_ = std::vector< CollocationGroup_ >( bounds.size() - 1 );
  for ( size_t g = 0; g < group_buffers_.size(); ++g )
  {
    group_buffers_[ g ].first_thread_ = bounds[ g ];
    group_buffers_[ g ].spikes_.resize( kernel().mpi_manager.get_num_processes() );
    group_buffers_[ g ].spikes_next_.resize( kernel().mpi_manager.get_num_processes() );
    // sized for all threads, so that any division into groups fits
    group_buffers_[ g ].occupancy_ =
      std::vector< OccupancyWord_ >( ( num_threads + OccupancyWord_::NUM_BITS - 1 ) / OccupancyWord_::NUM_BITS );
    group_buffers_[ g ].marked_.reserve( num_threads );
  }

  send_buffer_spike_data_.clear();
  send_buffer_off_grid_spike_data_.clear();

  resize_send_recv_buffers_spike_data_();
}

void
EventDeliveryManager::configure_spike_register()
{
#pragma omp parallel
  {
    const size_t tid = kernel().vp_manager.get_thread_id();
    reset_spike_register_( tid );
  }
}

void
EventDeliveryManager::configure_secondary_buffers()
{
  send_buffer_secondary_events_.clear();
  send_buffer_secondary_events_.resize( kernel().mpi_manager.get_send_buffer_size_secondary_events_in_int() );
  recv_buffer_secondary_events_.clear();
  recv_buffer_secondary_events_.resize( kernel().mpi_manager.get_recv_buffer_size_secondary_events_in_int() );
}

void
EventDeliveryManager::init_moduli()
{
  long min_delay = kernel().connection_manager.get_min_delay();
  long max_delay = kernel().connection_manager.get_max_delay();
  assert( min_delay != 0 );
  assert( max_delay != 0 );

  // Ring buffers use modulos to determine where to store incoming events
  // with given time stamps, relative to the beginning of the slice in which
  // the spikes are delivered from the queue, ie, the slice after the one
  // in which they were generated. The pertaining offsets are 0..max_delay-1.
  // The table covers two periods, so that offset + d never needs a wrap-around.
  num_moduli_ = min_delay + max_delay;
  moduli_.resize( 2 * num_moduli_ );
  for ( long i = 0; i < 2 * num_moduli_; ++i )
  {
    moduli_[ i ] = i % num_moduli_;
  }

  // Slice-based ring-buffers have one bin per min_delay steps,
  // up to max_delay.  Time is counted as for normal ring buffers.
  // The slice_moduli_ table maps time steps to these bins; it is periodic in the clock with period min_delay * nbuff.
  const long nbuff = static_cast< long >( std::ceil( static_cast< double >( min_delay + max_delay ) / min_delay ) );
  slice_moduli_period_ = min_delay * nbuff;
  slice_moduli_.resize( slice_moduli_period_ + num_moduli_ );
  for ( long i = 0; i < slice_moduli_period_ + num_moduli_; ++i )
  {
    slice_moduli_[ i ] = ( i / min_delay ) % nbuff;
  }

  update_moduli();
}

void
EventDeliveryManager::update_moduli()
{
  assert( num_moduli_ > 0 );
  const long steps = kernel().simulation_manager.get_clock().get_steps();
  offsets_.moduli_offset_ = steps % num_moduli_;
  offsets_.slice_moduli_offset_ = steps % slice_moduli_period_;
}

void
EventDeliveryManager::reset_counters()
{
  for ( auto& spike_counter : local_spike_counter_ )
  {
    spike_counter = 0;
  }
}

void
EventDeliveryManager::reset_timers_for_preparation()
{
  sw_communicate_target_data_.reset();
}

void
EventDeliveryManager::reset_timers_for_dynamics()
{
  sw_collocate_spike_data_.reset();
  sw_communicate_spike_data_.reset();
}

void
EventDeliveryManager::write_done_marker_secondary_events_( const bool done )
{
  // write done marker at last position in every chunk
  for ( size_t rank = 0; rank < kernel().mpi_manager.get_num_processes(); ++rank )
  {
    send_buffer_secondary_events_[ kernel().mpi_manager.get_done_marker_position_in_secondary_events_send_buffer(
      rank ) ] = done;
  }
}

void
EventDeliveryManager::gather_secondary_events( const bool done )
{
  write_done_marker_secondary_events_( done );
  kernel().mpi_manager.communicate_secondary_events_Alltoallv(
    send_buffer_secondary_events_, recv_buffer_secondary_events_ );
}

bool
EventDeliveryManager::deliver_secondary_events( const size_t tid, const bool called_from_wfr_update )
{
  return kernel().connection_manager.deliver_secondary_events(
    tid, called_from_wfr_update, recv_buffer_secondary_events_ );
}

bool
EventDeliveryManager::use_group_collocation() const
{
  return collocation_groups_ > 1 and kernel().vp_manager.get_num_threads() > 1 and not off_grid_spiking_
    and ( kernel().mpi_manager.get_num_processes() > 1 or kernel().connection_manager.use_compressed_spikes() );
}

void
EventDeliveryManager::collocate_groups( const size_t tid )
{
  // only the first thread of a group collocates it
  const auto group = std::ranges::find( group_buffers_, tid, &CollocationGroup_::first_thread_ );
  if ( group != group_buffers_.end() )
  {
    collocate_group( group - group_buffers_.begin() );
  }
}

void
EventDeliveryManager::mark_register( const size_t tid )
{
  if ( emitted_spikes_register_[ tid ]->empty() )
  {
    return;
  }
  // the group of tid is the last one that begins at or before tid
  auto& group = *( std::ranges::upper_bound( group_buffers_, tid, {}, &CollocationGroup_::first_thread_ ) - 1 );
  const size_t i = tid - group.first_thread_;
  // relaxed: the barrier orders the marks before the collocation of the group (see CollocationGroup_::occupancy_)
  group.occupancy_[ i / OccupancyWord_::NUM_BITS ].bits_.fetch_or(
    uint64_t( 1 ) << ( i % OccupancyWord_::NUM_BITS ), std::memory_order_relaxed );
}

void
EventDeliveryManager::collocate_group( const size_t g )
{
  const size_t first = collocation_group_begin_( g );
  const size_t last = collocation_group_begin_( g + 1 );
  // Only the master thread records this master-only stopwatch, so it measures the collocation of the groups the
  // master thread collocates (group 0 if it leads or completes it), not of all groups. With several MPI processes,
  // the same stopwatch also measures the concatenation in gather_spike_data_; the time the master thread waits there
  // for the other groups is not included.
  sw_collocate_spike_data_.start();
  for ( auto& buffer : group_buffers_[ g ].spikes_next_ )
  {
    buffer.clear();
  }
  // Visit only the marked registers, in the order of the threads, so that the group buffers receive the spikes in the
  // same order as before and results stay bitwise identical. Every register lies in the cache of the core whose thread
  // wrote it. Its cache lines are requested in two batches, first all vector headers, then the first data line of each
  // register, so that the transfers from the cores of the group overlap instead of following one another (group
  // prefetching); the copy then finds the lines in the cache. In a micro-benchmark with 256 threads the bitmap with the
  // two batches shortened the time from the last arrival to the release by 1-2 us on an Intel Xeon 6980P node and by
  // 1-7 us on an AMD EPYC 9754 node against visiting all registers one after the other. The batches are bounded by the
  // threads of the group.
  auto& marked = group_buffers_[ g ].marked_;
  marked.clear();
  for ( size_t w = 0; w * OccupancyWord_::NUM_BITS < last - first; ++w )
  {
    auto bits = group_buffers_[ g ].occupancy_[ w ].bits_.exchange( 0, std::memory_order_relaxed );
    while ( bits != 0 )
    {
      marked.push_back( first + w * OccupancyWord_::NUM_BITS + std::countr_zero( bits ) );
      bits &= bits - 1;  // clear the lowest set bit
    }
  }
  assert( marked.empty() or marked.back() < last );
  // the invariant the visit relies on: every register without a mark is empty, so skipping it loses no spike
  assert( std::count_if( emitted_spikes_register_.begin() + first,
            emitted_spikes_register_.begin() + last,
            []( const auto* reg ) { return not reg->empty(); } )
    == static_cast< std::ptrdiff_t >( marked.size() ) );
  for ( const auto t : marked )
  {
    __builtin_prefetch( emitted_spikes_register_[ t ] );
  }
  for ( const auto t : marked )
  {
    __builtin_prefetch( emitted_spikes_register_[ t ]->data() );
  }
  for ( const auto t : marked )
  {
    for ( const SpikeDataWithRank& e : *emitted_spikes_register_[ t ] )
    {
      group_buffers_[ g ].spikes_next_[ e.rank ].push_back( e.spike_data );
    }
  }
  sw_collocate_spike_data_.stop();
  groups_collocated_.value_.fetch_add( 1, std::memory_order_release );
}

void
EventDeliveryManager::gather_spike_data()
{
  if ( use_group_collocation() )
  {
    // Wait for the other groups; the first thread of the first group is the master thread. With one barrier per cycle
    // all groups are complete before the master step, and the wait ends at once.
    unsigned int spins = 0;
    while ( groups_collocated_.value_.load( std::memory_order_acquire ) < group_buffers_.size() )
    {
      if ( spins < 100 )
      {
        // Pause briefly. This keeps the waiting thread from competing with the other
        // hardware thread on the same core, but it does not give up the core.
#if defined( __x86_64__ ) or defined( _M_X64 )
        _mm_pause();
#elif defined( __aarch64__ )
        __asm__ __volatile__( "yield" );
#endif
        ++spins;
      }
      else
      {
        // Give the rest of the time slice back to the operating system. This is the
        // only help when there are more threads than cores, as on CI runners.
        std::this_thread::yield();
      }
    }
    // All groups have collocated, and no thread reads the sets of spikes during the swap: with two barriers the other
    // threads wait at the second barrier or look up their group (first_thread_, which the swap does not touch), with
    // one barrier they wait in it. The wait above is needed also with one MPI process, since the swap must not precede
    // the collocation of any group.
    groups_collocated_.value_.store( 0, std::memory_order_relaxed );
    for ( auto& group : group_buffers_ )
    {
      group.spikes_.swap( group.spikes_next_ );
    }
    if ( kernel().mpi_manager.get_num_processes() == 1 )
    {
      // no communication: every thread delivers directly from the buffers of the groups
      return;
    }
  }

  if ( off_grid_spiking_ )
  {
    gather_spike_data_( send_buffer_off_grid_spike_data_, recv_buffer_off_grid_spike_data_ );
  }
  else
  {
    gather_spike_data_( send_buffer_spike_data_, recv_buffer_spike_data_ );
  }
}

template < typename SpikeDataT >
void
EventDeliveryManager::gather_spike_data_( std::vector< SpikeDataT >& send_buffer,
  std::vector< SpikeDataT >& recv_buffer )
{
  // NOTE: For meaning and logic of SpikeData flags for detecting complete transmission
  //       and information for shrink/grow, see comment in spike_data.h.

  const size_t old_buff_size_per_rank = kernel().mpi_manager.get_send_recv_count_spike_data_per_rank();

  if ( global_max_spikes_per_rank_ < send_recv_buffer_shrink_limit_ * old_buff_size_per_rank )
  {
    const size_t new_buff_size_per_rank =
      std::max( 2UL, static_cast< size_t >( ( 1 + send_recv_buffer_shrink_spare_ ) * global_max_spikes_per_rank_ ) );
    kernel().mpi_manager.set_buffer_size_spike_data(
      kernel().mpi_manager.get_num_processes() * new_buff_size_per_rank );
    resize_send_recv_buffers_spike_data_();
    send_recv_buffer_resize_log_.add_entry( global_max_spikes_per_rank_, new_buff_size_per_rank );
  }

  /* The following do-while loop is executed
   * - once if all spikes fit into current send buffers on all ranks
   * - twice if send buffer size needs to be increased to fit in all spikes
   */
  bool all_spikes_transmitted = false;
  do
  {
    // Need to get new positions in case buffer size has changed
    SendBufferPosition send_buffer_position;

    sw_collocate_spike_data_.start();

    // Set marker at end of each chunk to DEFAULT
    reset_complete_marker_spike_data_( send_buffer_position, send_buffer );
    std::vector< size_t > num_spikes_per_rank( kernel().mpi_manager.get_num_processes(), 0 );

    // Collocate spikes to send buffer
    if ( use_group_collocation() )
    {
      concatenate_group_buffers_( send_buffer_position, send_buffer, num_spikes_per_rank );
    }
    else
    {
      collocate_spike_data_buffers_( send_buffer_position, emitted_spikes_register_, send_buffer, num_spikes_per_rank );
    }

    if ( off_grid_spiking_ )
    {
      collocate_spike_data_buffers_(
        send_buffer_position, off_grid_emitted_spikes_register_, send_buffer, num_spikes_per_rank );
    }

    // Largest number of spikes sent from this rank to any other rank.
    const auto local_max_spikes_per_rank = *std::max_element( num_spikes_per_rank.begin(), num_spikes_per_rank.end() );

    // At this point, all send_buffer entries with spikes to be transmitted, as well
    // as all chunk-end entries, have marker DEFAULT.
    set_end_marker_( send_buffer_position, send_buffer, local_max_spikes_per_rank );

    sw_collocate_spike_data_.stop();
    sw_communicate_spike_data_.start();
#ifdef MPI_SYNC_TIMER
    // We introduce an explicit barrier at this point to measure how long each process idles until all other processes
    // reached this point as well. This barrier is directly followed by another implicit barrier due to global
    // communication.
    kernel().get_mpi_synchronization_stopwatch().start();
    kernel().mpi_manager.synchronize();
    kernel().get_mpi_synchronization_stopwatch().stop();
#endif

    // Given that we templatize by plain vs offgrid, this if should not be necessary, but ...
    if ( off_grid_spiking_ )
    {
      kernel().mpi_manager.communicate_off_grid_spike_data_Alltoall( send_buffer, recv_buffer );
    }
    else
    {
      kernel().mpi_manager.communicate_spike_data_Alltoall( send_buffer, recv_buffer );
    }

    sw_communicate_spike_data_.stop();

    global_max_spikes_per_rank_ = get_global_max_spikes_per_rank_( send_buffer_position, recv_buffer );

    all_spikes_transmitted =
      global_max_spikes_per_rank_ <= kernel().mpi_manager.get_send_recv_count_spike_data_per_rank();

    if ( not all_spikes_transmitted )
    {
      const size_t new_buff_size_per_rank =
        static_cast< size_t >( ( 1 + send_recv_buffer_grow_extra_ ) * global_max_spikes_per_rank_ );

      kernel().mpi_manager.set_buffer_size_spike_data(
        kernel().mpi_manager.get_num_processes() * new_buff_size_per_rank );
      resize_send_recv_buffers_spike_data_();
      send_recv_buffer_resize_log_.add_entry( global_max_spikes_per_rank_, new_buff_size_per_rank );
    }

  } while ( not all_spikes_transmitted );

  // We cannot shrink buffers here, because they first need to be read out by
  // deliver events. Shrinking will happen at beginning of next gather.

  /* emitted_spike_register is cleared by deliver_events in a thread-parallel context.
     We could in principle clear it here, but since it can conveniently be done thread-parallel,
     it is best to postpone.
   */
}

template < typename SpikeDataWithRankT, typename SpikeDataT >
void
EventDeliveryManager::collocate_spike_data_buffers_( SendBufferPosition& send_buffer_position,
  std::vector< std::vector< SpikeDataWithRankT >* >& emitted_spikes_register,
  std::vector< SpikeDataT >& send_buffer,
  std::vector< size_t >& num_spikes_per_rank )
{
  // First dimension: loop over writing thread
  for ( auto& emitted_spikes_per_thread : emitted_spikes_register )
  {
    // Second dimension: loop over entries
    for ( auto& emitted_spike : *emitted_spikes_per_thread )
    {
      const size_t rank = emitted_spike.rank;

      // We need to count here even though send_buffer_position also counts,
      // but send_buffer_position will only count spikes actually written,
      // we need all spikes to have information for buffer resizing.
      ++num_spikes_per_rank[ rank ];

      // We do not break if condition is false, because there may be spikes that
      // can be sent to other ranks than the one that is full.
      if ( not send_buffer_position.is_chunk_filled( rank ) )
      {
        send_buffer[ send_buffer_position.idx( rank ) ] = emitted_spike.spike_data;
        send_buffer_position.increase( rank );
      }
    }
  }
}

template < typename SpikeDataT >
void
EventDeliveryManager::concatenate_group_buffers_( SendBufferPosition& send_buffer_position,
  std::vector< SpikeDataT >& send_buffer,
  std::vector< size_t >& num_spikes_per_rank )
{
  // At the moment, the master thread copies the buffers of all groups alone. The first thread
  // of each group could instead write its spikes directly into the send buffer, at the positions
  // that follow from the numbers of spikes of the groups before it, counted per target rank.
  // That requires these numbers first, and it must keep the order of the groups. It must also
  // keep the behaviour when a chunk is full: all spikes are counted, only those that fit are
  // written, and the caller repeats the call with a larger send buffer.
  //
  // The buffers were written by the collocating threads on other cores. Request their cache lines in two batches,
  // first all vector headers, then the data, so that the transfers overlap (as in collocate_group(); bound and
  // measurement: see MAX_PREFETCHED_GROUP_BUFFERS).
  if ( group_buffers_.size() * kernel().mpi_manager.get_num_processes() <= MAX_PREFETCHED_GROUP_BUFFERS )
  {
    for ( const auto& group : group_buffers_ )
    {
      for ( const auto& spikes : group.spikes_ )
      {
        __builtin_prefetch( &spikes );
      }
    }
    for ( const auto& group : group_buffers_ )
    {
      for ( const auto& spikes : group.spikes_ )
      {
        if ( not spikes.empty() )  // an empty buffer keeps its old capacity
        {
          __builtin_prefetch( spikes.data() );
        }
      }
    }
  }
  // as in collocate_spike_data_buffers_(): all spikes are counted, only those that fit into the chunk are written
  for ( const auto& group : group_buffers_ )
  {
    for ( size_t rank = 0; rank < group.spikes_.size(); ++rank )
    {
      num_spikes_per_rank[ rank ] += group.spikes_[ rank ].size();
      for ( const SpikeData& spike_data : group.spikes_[ rank ] )
      {
        if ( send_buffer_position.is_chunk_filled( rank ) )
        {
          break;
        }
        send_buffer[ send_buffer_position.idx( rank ) ] = spike_data;
        send_buffer_position.increase( rank );
      }
    }
  }
}

template < typename SpikeDataT >
void
EventDeliveryManager::set_end_marker_( const SendBufferPosition& send_buffer_position,
  std::vector< SpikeDataT >& send_buffer,
  size_t local_max_spikes_per_rank )
{
  // See comment in spike_data.h for logic.
  const bool collocate_complete = local_max_spikes_per_rank
    <= static_cast< size_t >( kernel().mpi_manager.get_send_recv_count_spike_data_per_rank() );

  for ( size_t rank = 0; rank < kernel().mpi_manager.get_num_processes(); ++rank )
  {
    const size_t end_idx = send_buffer_position.end( rank ) - 1;
    if ( not collocate_complete )
    {
      SpikeDataT dummy;
      dummy.set_lcid( local_max_spikes_per_rank );
      dummy.set_invalid_marker();
      send_buffer[ end_idx ] = dummy;
      continue;
    }

    const size_t next_write_idx = send_buffer_position.idx( rank );
    if ( next_write_idx == send_buffer_position.begin( rank ) )
    {
      // No spikes for this rank, mark by INVALID in begin
      send_buffer[ send_buffer_position.begin( rank ) ].set_invalid_marker();
    }
    else
    {
      // At least one spike, set END on last position written to
      send_buffer[ next_write_idx - 1 ].set_end_marker();
    }

    if ( next_write_idx < end_idx + 1 )
    {
      // at least one spike written, but none to end_idx, thus we need complete marker
      // and size information
      SpikeDataT dummy;
      dummy.set_lcid( local_max_spikes_per_rank );
      dummy.set_complete_marker();
      send_buffer[ end_idx ] = dummy;
    }
  }
}

template < typename SpikeDataT >
void
EventDeliveryManager::reset_complete_marker_spike_data_( const SendBufferPosition& send_buffer_position,
  std::vector< SpikeDataT >& send_buffer ) const
{
  for ( size_t rank = 0; rank < kernel().mpi_manager.get_num_processes(); ++rank )
  {
    const size_t idx = send_buffer_position.end( rank ) - 1;
    send_buffer[ idx ].reset_marker();
  }
}

template < typename SpikeDataT >
size_t
EventDeliveryManager::get_global_max_spikes_per_rank_( const SendBufferPosition& send_buffer_position,
  std::vector< SpikeDataT >& recv_buffer ) const
{
  // TODO: send_buffer_position not needed here, only used to get endpoint of each per-rank section of buffer

  size_t maximum = 0;
  for ( size_t target_rank = 0; target_rank < kernel().mpi_manager.get_num_processes(); ++target_rank )
  {
    const auto& end_entry = recv_buffer[ send_buffer_position.end( target_rank ) - 1 ];
    size_t max_per_thread_max_spikes_per_rank = 0;
    if ( end_entry.is_complete_marker() or end_entry.is_invalid_marker() )
    {
      max_per_thread_max_spikes_per_rank = end_entry.get_lcid();
    }
    else
    {
      assert( end_entry.is_end_marker() );
      max_per_thread_max_spikes_per_rank = kernel().mpi_manager.get_send_recv_count_spike_data_per_rank();
    }
    maximum = std::max( max_per_thread_max_spikes_per_rank, maximum );
  }
  return maximum;
}

void
EventDeliveryManager::deliver_events( const size_t tid )
{
  if ( deferred_[ tid ].active_ )
  {
    deliver_events_deferred_( tid );
    reset_spike_register_( tid );
    return;
  }
  if ( use_group_collocation() and kernel().mpi_manager.get_num_processes() == 1 )
  {
    deliver_events_from_groups_( tid );
    reset_spike_register_( tid );
    return;
  }

  // Software prefetching is a separate function, so that deliver_events_() is compiled from unchanged source.
  const bool prefetch = spike_delivery_prefetch_ and kernel().connection_manager.use_compressed_spikes();
  if ( off_grid_spiking_ )
  {
    if ( prefetch )
    {
      deliver_events_prefetch_( tid, recv_buffer_off_grid_spike_data_ );
    }
    else
    {
      deliver_events_( tid, recv_buffer_off_grid_spike_data_ );
    }
  }
  else
  {
    if ( prefetch )
    {
      deliver_events_prefetch_( tid, recv_buffer_spike_data_ );
    }
    else
    {
      deliver_events_( tid, recv_buffer_spike_data_ );
    }
  }
  reset_spike_register_( tid );
}

void
EventDeliveryManager::deliver_events_from_groups_( const size_t tid )
{
  // deliver only at beginning of time slice
  if ( kernel().simulation_manager.get_from_step() > 0 )
  {
    return;
  }

  const std::vector< ConnectorModel* >& cm = kernel().model_manager.get_connection_models( tid );

  // prepare Time objects for every possible time stamp within min_delay_
  std::vector< Time > prepared_timestamps( kernel().connection_manager.get_min_delay() );
  for ( size_t lag = 0; lag < static_cast< size_t >( kernel().connection_manager.get_min_delay() ); ++lag )
  {
    // Subtract min_delay because spikes were emitted in previous time slice and we use current clock.
    prepared_timestamps[ lag ] =
      kernel().simulation_manager.get_clock() + Time::step( lag + 1 - kernel().connection_manager.get_min_delay() );
  }

  // The buffers of the groups are delivered in the order of the groups, which is the order of the threads that emitted
  // the spikes, as the collocation into a send buffer does. Hence the order of the events in the ring buffers, and the
  // result, is the same as with the MPI buffers. As in deliver_events_(), the entries are processed in batches: the
  // independent look-ups in the compressed spike data (a row of num_threads entries per spike, usually not in the
  // cache) are issued together, then the events are sent.
  constexpr size_t SPIKES_PER_BATCH = 8;
  SpikeEvent se_batch[ SPIKES_PER_BATCH ];
  size_t syn_id_batch[ SPIKES_PER_BATCH ];
  size_t lcid_batch[ SPIKES_PER_BATCH ];

  // The buffers were written by the group leaders just before, so their cache lines are in the caches of other cores,
  // possibly on another socket. Requesting all lines at once lets these transfers overlap; otherwise every batch waits
  // for its line in turn. The buffers hold only the spikes of one cycle (a few cache lines).
#if defined( __GNUC__ ) || defined( __clang__ )
  for ( const auto& group : group_buffers_ )
  {
    const char* data = reinterpret_cast< const char* >( group.spikes_[ 0 ].data() );
    const size_t bytes = group.spikes_[ 0 ].size() * sizeof( SpikeData );
    for ( size_t offset = 0; offset < bytes; offset += 64 )
    {
      __builtin_prefetch( data + offset );
    }
  }
#endif

  for ( const auto& group : group_buffers_ )
  {
    const std::vector< SpikeData >& buffer = group.spikes_[ 0 ];  // single MPI process: target rank 0
    const size_t num_entries = buffer.size();
    for ( size_t start = 0; start < num_entries; start += SPIKES_PER_BATCH )
    {
      const size_t n = std::min( SPIKES_PER_BATCH, num_entries - start );
      for ( size_t j = 0; j < n; ++j )
      {
        const SpikeData& spike_data = buffer[ start + j ];
        se_batch[ j ].set_stamp( prepared_timestamps[ spike_data.get_lag() ] );
        se_batch[ j ].set_offset( spike_data.get_offset() );
        se_batch[ j ].set_flush_event_flag( spike_data.is_flush_event() );
        syn_id_batch[ j ] = spike_data.get_syn_id();
        // for compressed spikes lcid holds the index in the compressed_spike_data structure
        lcid_batch[ j ] = spike_data.get_lcid();
      }
      for ( size_t j = 0; j < n; ++j )
      {
        // find the spike-data entry for this thread
        lcid_batch[ j ] =
          kernel().connection_manager.get_compressed_spike_data_lcid( tid, syn_id_batch[ j ], lcid_batch[ j ] );
      }
      for ( size_t j = 0; j < n; ++j )
      {
        if ( lcid_batch[ j ] != invalid_lcid )
        {
          // non-local sender -> receiver retrieves ID of sender Node from SourceTable based on tid, syn_id, lcid
          // only if needed, as this is computationally costly
          se_batch[ j ].set_sender_node_id_info( tid, syn_id_batch[ j ], lcid_batch[ j ] );
        }
      }
      for ( size_t j = 0; j < n; ++j )
      {
        if ( lcid_batch[ j ] != invalid_lcid )
        {
          kernel().connection_manager.send( tid, syn_id_batch[ j ], lcid_batch[ j ], cm, se_batch[ j ] );
        }
      }
    }
  }
}

template < typename SpikeDataT >
void
EventDeliveryManager::deliver_events_( const size_t tid, const std::vector< SpikeDataT >& recv_buffer )
{
  // deliver only at beginning of time slice
  if ( kernel().simulation_manager.get_from_step() > 0 )
  {
    return;
  }

  const size_t spike_buffer_size_per_rank = kernel().mpi_manager.get_send_recv_count_spike_data_per_rank();
  const std::vector< ConnectorModel* >& cm = kernel().model_manager.get_connection_models( tid );

  // prepare Time objects for every possible time stamp within min_delay_
  std::vector< Time > prepared_timestamps( kernel().connection_manager.get_min_delay() );
  for ( size_t lag = 0; lag < static_cast< size_t >( kernel().connection_manager.get_min_delay() ); ++lag )
  {
    // Subtract min_delay because spikes were emitted in previous time slice and we use current clock.
    prepared_timestamps[ lag ] =
      kernel().simulation_manager.get_clock() + Time::step( lag + 1 - kernel().connection_manager.get_min_delay() );
  }

  // Deliver spikes sent by each rank in order
  for ( size_t rank = 0; rank < kernel().mpi_manager.get_num_processes(); ++rank )
  {
    // Continue with next rank if no spikes were sent by current rank
    if ( recv_buffer[ rank * spike_buffer_size_per_rank ].is_invalid_marker() )
    {
      continue;
    }

    // Find number of spikes received from current rank
    size_t num_spikes_received = 0;
    for ( size_t i = 0; i < spike_buffer_size_per_rank; ++i )
    {
      const SpikeDataT& spike_data = recv_buffer[ rank * spike_buffer_size_per_rank + i ];

      // break if this was the last valid entry from this rank
      if ( spike_data.is_end_marker() )
      {
        num_spikes_received = i + 1;
        break;
      }
    }

    // For each batch, extract data first from receive buffer into value-specific arrays, then deliver from these arrays
    constexpr size_t SPIKES_PER_BATCH = 8;
    const size_t num_batches = num_spikes_received / SPIKES_PER_BATCH;
    const size_t num_remaining_entries = num_spikes_received - num_batches * SPIKES_PER_BATCH;

    SpikeEvent se_batch[ SPIKES_PER_BATCH ];
    size_t tid_batch[ SPIKES_PER_BATCH ];
    size_t syn_id_batch[ SPIKES_PER_BATCH ];
    size_t lcid_batch[ SPIKES_PER_BATCH ];

    if ( not kernel().connection_manager.use_compressed_spikes() )
    {
      for ( size_t i = 0; i < num_batches; ++i )
      {
        for ( size_t j = 0; j < SPIKES_PER_BATCH; ++j )
        {
          const SpikeDataT& spike_data = recv_buffer[ rank * spike_buffer_size_per_rank + i * SPIKES_PER_BATCH + j ];
          se_batch[ j ].set_stamp( prepared_timestamps[ spike_data.get_lag() ] );
          se_batch[ j ].set_offset( spike_data.get_offset() );
          se_batch[ j ].set_flush_event_flag( spike_data.is_flush_event() );
          tid_batch[ j ] = spike_data.get_tid();
          syn_id_batch[ j ] = spike_data.get_syn_id();
          lcid_batch[ j ] = spike_data.get_lcid();
          se_batch[ j ].set_sender_node_id_info( tid_batch[ j ], syn_id_batch[ j ], lcid_batch[ j ] );
        }
        for ( size_t j = 0; j < SPIKES_PER_BATCH; ++j )
        {
          if ( tid_batch[ j ] == tid )
          {
            kernel().connection_manager.send( tid_batch[ j ], syn_id_batch[ j ], lcid_batch[ j ], cm, se_batch[ j ] );
          }
        }
      }

      // Processed all regular-sized batches, now do remainder
      for ( size_t j = 0; j < num_remaining_entries; ++j )
      {
        const SpikeDataT& spike_data =
          recv_buffer[ rank * spike_buffer_size_per_rank + num_batches * SPIKES_PER_BATCH + j ];
        se_batch[ j ].set_stamp( prepared_timestamps[ spike_data.get_lag() ] );
        se_batch[ j ].set_offset( spike_data.get_offset() );
        se_batch[ j ].set_flush_event_flag( spike_data.is_flush_event() );
        tid_batch[ j ] = spike_data.get_tid();
        syn_id_batch[ j ] = spike_data.get_syn_id();
        lcid_batch[ j ] = spike_data.get_lcid();
        se_batch[ j ].set_sender_node_id_info( tid_batch[ j ], syn_id_batch[ j ], lcid_batch[ j ] );
      }
      for ( size_t j = 0; j < num_remaining_entries; ++j )
      {
        if ( tid_batch[ j ] == tid )
        {
          kernel().connection_manager.send( tid_batch[ j ], syn_id_batch[ j ], lcid_batch[ j ], cm, se_batch[ j ] );
        }
      }
    }
    else  // compressed spikes
    {
      for ( size_t i = 0; i < num_batches; ++i )
      {
        for ( size_t j = 0; j < SPIKES_PER_BATCH; ++j )
        {
          const SpikeDataT& spike_data = recv_buffer[ rank * spike_buffer_size_per_rank + i * SPIKES_PER_BATCH + j ];

          se_batch[ j ].set_stamp( prepared_timestamps[ spike_data.get_lag() ] );
          se_batch[ j ].set_offset( spike_data.get_offset() );
          se_batch[ j ].set_flush_event_flag( spike_data.is_flush_event() );
          syn_id_batch[ j ] = spike_data.get_syn_id();
          // for compressed spikes lcid holds the index in the
          // compressed_spike_data structure
          lcid_batch[ j ] = spike_data.get_lcid();
        }
        for ( size_t j = 0; j < SPIKES_PER_BATCH; ++j )
        {
          // find the spike-data entry for this thread
          lcid_batch[ j ] =
            kernel().connection_manager.get_compressed_spike_data_lcid( tid, syn_id_batch[ j ], lcid_batch[ j ] );
        }
        for ( size_t j = 0; j < SPIKES_PER_BATCH; ++j )
        {
          if ( lcid_batch[ j ] != invalid_lcid )
          {
            // non-local sender -> receiver retrieves ID of sender Node from SourceTable based on tid, syn_id, lcid
            // only if needed, as this is computationally costly
            se_batch[ j ].set_sender_node_id_info( tid, syn_id_batch[ j ], lcid_batch[ j ] );
          }
        }
        for ( size_t j = 0; j < SPIKES_PER_BATCH; ++j )
        {
          if ( lcid_batch[ j ] != invalid_lcid )
          {
            kernel().connection_manager.send( tid, syn_id_batch[ j ], lcid_batch[ j ], cm, se_batch[ j ] );
          }
        }
      }

      // Processed all regular-sized batches, now do remainder
      for ( size_t j = 0; j < num_remaining_entries; ++j )
      {
        const SpikeDataT& spike_data =
          recv_buffer[ rank * spike_buffer_size_per_rank + num_batches * SPIKES_PER_BATCH + j ];
        se_batch[ j ].set_stamp( prepared_timestamps[ spike_data.get_lag() ] );
        se_batch[ j ].set_offset( spike_data.get_offset() );
        se_batch[ j ].set_flush_event_flag( spike_data.is_flush_event() );
        syn_id_batch[ j ] = spike_data.get_syn_id();
        // for compressed spikes lcid holds the index in the
        // compressed_spike_data structure
        lcid_batch[ j ] = spike_data.get_lcid();
      }
      for ( size_t j = 0; j < num_remaining_entries; ++j )
      {
        // find the spike-data entry for this thread
        lcid_batch[ j ] =
          kernel().connection_manager.get_compressed_spike_data_lcid( tid, syn_id_batch[ j ], lcid_batch[ j ] );
      }
      for ( size_t j = 0; j < num_remaining_entries; ++j )
      {
        if ( lcid_batch[ j ] != invalid_lcid )
        {
          // non-local sender -> receiver retrieves ID of sender Node from SourceTable based on tid, syn_id, lcid
          // only if needed, as this is computationally costly
          se_batch[ j ].set_sender_node_id_info( tid, syn_id_batch[ j ], lcid_batch[ j ] );
        }
      }
      for ( size_t j = 0; j < num_remaining_entries; ++j )
      {
        if ( lcid_batch[ j ] != invalid_lcid )
        {
          kernel().connection_manager.send( tid, syn_id_batch[ j ], lcid_batch[ j ], cm, se_batch[ j ] );
        }
      }
    }  // if-else not compressed
  }  // for rank
}


template < typename SpikeDataT >
void
EventDeliveryManager::deliver_events_prefetch_( const size_t tid, const std::vector< SpikeDataT >& recv_buffer )
{
  // deliver only at beginning of time slice
  if ( kernel().simulation_manager.get_from_step() > 0 )
  {
    return;
  }

  const size_t spike_buffer_size_per_rank = kernel().mpi_manager.get_send_recv_count_spike_data_per_rank();
  const std::vector< ConnectorModel* >& cm = kernel().model_manager.get_connection_models( tid );

  // prepare Time objects for every possible time stamp within min_delay_
  std::vector< Time > prepared_timestamps( kernel().connection_manager.get_min_delay() );
  for ( size_t lag = 0; lag < static_cast< size_t >( kernel().connection_manager.get_min_delay() ); ++lag )
  {
    // Subtract min_delay because spikes were emitted in previous time slice and we use current clock.
    prepared_timestamps[ lag ] =
      kernel().simulation_manager.get_clock() + Time::step( lag + 1 - kernel().connection_manager.get_min_delay() );
  }

  // Deliver spikes sent by each rank in order
  for ( size_t rank = 0; rank < kernel().mpi_manager.get_num_processes(); ++rank )
  {
    // Continue with next rank if no spikes were sent by current rank
    if ( recv_buffer[ rank * spike_buffer_size_per_rank ].is_invalid_marker() )
    {
      continue;
    }

    // Find number of spikes received from current rank
    size_t num_spikes_received = 0;
    for ( size_t i = 0; i < spike_buffer_size_per_rank; ++i )
    {
      const SpikeDataT& spike_data = recv_buffer[ rank * spike_buffer_size_per_rank + i ];

      // break if this was the last valid entry from this rank
      if ( spike_data.is_end_marker() )
      {
        num_spikes_received = i + 1;
        break;
      }
    }

    // For each batch, extract data first from receive buffer into value-specific arrays, then deliver from these arrays
    constexpr size_t SPIKES_PER_BATCH = 8;
    const size_t num_batches = num_spikes_received / SPIKES_PER_BATCH;
    const size_t num_remaining_entries = num_spikes_received - num_batches * SPIKES_PER_BATCH;

    SpikeEvent se_batch[ SPIKES_PER_BATCH ];
    size_t syn_id_batch[ SPIKES_PER_BATCH ];
    size_t lcid_batch[ SPIKES_PER_BATCH ];

    // compressed spikes only (see deliver_events()): the full batches with software prefetching, the remainder as in
    // deliver_events_()
    deliver_batches_prefetch_(
      tid, &recv_buffer[ rank * spike_buffer_size_per_rank ], num_batches, prepared_timestamps, cm );

    // Processed all regular-sized batches, now do remainder
    for ( size_t j = 0; j < num_remaining_entries; ++j )
    {
      const SpikeDataT& spike_data =
        recv_buffer[ rank * spike_buffer_size_per_rank + num_batches * SPIKES_PER_BATCH + j ];
      se_batch[ j ].set_stamp( prepared_timestamps[ spike_data.get_lag() ] );
      se_batch[ j ].set_offset( spike_data.get_offset() );
      se_batch[ j ].set_flush_event_flag( spike_data.is_flush_event() );
      syn_id_batch[ j ] = spike_data.get_syn_id();
      // for compressed spikes lcid holds the index in the
      // compressed_spike_data structure
      lcid_batch[ j ] = spike_data.get_lcid();
    }
    for ( size_t j = 0; j < num_remaining_entries; ++j )
    {
      // find the spike-data entry for this thread
      lcid_batch[ j ] =
        kernel().connection_manager.get_compressed_spike_data_lcid( tid, syn_id_batch[ j ], lcid_batch[ j ] );
    }
    for ( size_t j = 0; j < num_remaining_entries; ++j )
    {
      if ( lcid_batch[ j ] != invalid_lcid )
      {
        // non-local sender -> receiver retrieves ID of sender Node from SourceTable based on tid, syn_id, lcid
        // only if needed, as this is computationally costly
        se_batch[ j ].set_sender_node_id_info( tid, syn_id_batch[ j ], lcid_batch[ j ] );
      }
    }
    for ( size_t j = 0; j < num_remaining_entries; ++j )
    {
      if ( lcid_batch[ j ] != invalid_lcid )
      {
        kernel().connection_manager.send( tid, syn_id_batch[ j ], lcid_batch[ j ], cm, se_batch[ j ] );
      }
    }
  }  // for rank
}

template < typename SpikeDataT >
void
EventDeliveryManager::deliver_batches_prefetch_( const size_t tid,
  const SpikeDataT* const entries,
  const size_t num_batches,
  const std::vector< Time >& prepared_timestamps,
  const std::vector< ConnectorModel* >& cm )
{
  constexpr size_t SPIKES_PER_BATCH = 8;
  // Distances, in batches ahead of the batch being delivered, at which the stages work on a batch. Every stage needs
  // the memory prefetched by the stage before it.
  constexpr size_t D_ROW = 4;             // prefetch the header of the row in the compressed spike data
  constexpr size_t D_ENTRY = 3;           // read the header, prefetch the entry of this thread in the row
  constexpr size_t D_LOOKUP = 2;          // read the entry (look-up), prefetch the first connection of a hit
  constexpr size_t SLOTS = D_LOOKUP + 1;  // batches whose look-up results are held at the same time

  const ConnectionManager& conn_manager = kernel().connection_manager;

  synindex syn_id[ SLOTS ][ SPIKES_PER_BATCH ];
  size_t lcid[ SLOTS ][ SPIKES_PER_BATCH ];

  const auto prefetch_rows = [ & ]( const size_t b )
  {
    for ( size_t j = 0; j < SPIKES_PER_BATCH; ++j )
    {
      const SpikeDataT& spike_data = entries[ b * SPIKES_PER_BATCH + j ];
      conn_manager.prefetch_compressed_spike_data_row( tid, spike_data.get_syn_id(), spike_data.get_lcid() );
    }
  };
  const auto prefetch_entries = [ & ]( const size_t b )
  {
    for ( size_t j = 0; j < SPIKES_PER_BATCH; ++j )
    {
      const SpikeDataT& spike_data = entries[ b * SPIKES_PER_BATCH + j ];
      conn_manager.prefetch_compressed_spike_data_entry( tid, spike_data.get_syn_id(), spike_data.get_lcid() );
    }
  };
  const auto look_up = [ & ]( const size_t b )
  {
    const size_t slot = b % SLOTS;
    for ( size_t j = 0; j < SPIKES_PER_BATCH; ++j )
    {
      const SpikeDataT& spike_data = entries[ b * SPIKES_PER_BATCH + j ];
      syn_id[ slot ][ j ] = spike_data.get_syn_id();
      // for compressed spikes lcid holds the index in the compressed_spike_data structure
      lcid[ slot ][ j ] =
        kernel().connection_manager.get_compressed_spike_data_lcid( tid, syn_id[ slot ][ j ], spike_data.get_lcid() );
      if ( lcid[ slot ][ j ] != invalid_lcid )
      {
        conn_manager.prefetch_connection( tid, syn_id[ slot ][ j ], lcid[ slot ][ j ] );
      }
    }
  };

  // fill the pipeline
  for ( size_t b = 0; b < std::min( D_ROW, num_batches ); ++b )
  {
    prefetch_rows( b );
  }
  for ( size_t b = 0; b < std::min( D_ENTRY, num_batches ); ++b )
  {
    prefetch_entries( b );
  }
  for ( size_t b = 0; b < std::min( D_LOOKUP, num_batches ); ++b )
  {
    look_up( b );
  }

  SpikeEvent se_batch[ SPIKES_PER_BATCH ];
  for ( size_t i = 0; i < num_batches; ++i )
  {
    if ( i + D_ROW < num_batches )
    {
      prefetch_rows( i + D_ROW );
    }
    if ( i + D_ENTRY < num_batches )
    {
      prefetch_entries( i + D_ENTRY );
    }
    if ( i + D_LOOKUP < num_batches )
    {
      look_up( i + D_LOOKUP );
    }

    // deliver batch i exactly as deliver_events_() does
    const size_t slot = i % SLOTS;
    for ( size_t j = 0; j < SPIKES_PER_BATCH; ++j )
    {
      const SpikeDataT& spike_data = entries[ i * SPIKES_PER_BATCH + j ];
      se_batch[ j ].set_stamp( prepared_timestamps[ spike_data.get_lag() ] );
      se_batch[ j ].set_offset( spike_data.get_offset() );
      se_batch[ j ].set_flush_event_flag( spike_data.is_flush_event() );
    }
    for ( size_t j = 0; j < SPIKES_PER_BATCH; ++j )
    {
      if ( lcid[ slot ][ j ] != invalid_lcid )
      {
        // non-local sender -> receiver retrieves ID of sender Node from SourceTable based on tid, syn_id, lcid
        // only if needed, as this is computationally costly
        se_batch[ j ].set_sender_node_id_info( tid, syn_id[ slot ][ j ], lcid[ slot ][ j ] );
      }
    }
    for ( size_t j = 0; j < SPIKES_PER_BATCH; ++j )
    {
      if ( lcid[ slot ][ j ] != invalid_lcid )
      {
        kernel().connection_manager.send( tid, syn_id[ slot ][ j ], lcid[ slot ][ j ], cm, se_batch[ j ] );
      }
    }
  }
}

void
EventDeliveryManager::gather_target_data( const size_t tid )
{
  assert( not kernel().connection_manager.is_source_table_cleared() );

  // assume all threads have some work to do
  gather_completed_checker_.set_false( tid );
  assert( gather_completed_checker_.all_false() );

  const AssignedRanks assigned_ranks = kernel().vp_manager.get_assigned_ranks( tid );

  kernel().connection_manager.prepare_target_table( tid );
  kernel().connection_manager.reset_source_table_entry_point( tid );

  while ( gather_completed_checker_.any_false() )
  {
    // assume this is the last gather round and change to false
    // otherwise
    gather_completed_checker_.set_true( tid );

#pragma omp master
    {
      if ( kernel().mpi_manager.adaptive_target_buffers() and buffer_size_target_data_has_changed_ )
      {
        resize_send_recv_buffers_target_data();
      }
    }  // of omp master; (no barrier)
    kernel().get_omp_synchronization_construction_stopwatch().start();
#pragma omp barrier
    kernel().get_omp_synchronization_construction_stopwatch().stop();

    kernel().connection_manager.restore_source_table_entry_point( tid );

    TargetSendBufferPosition send_buffer_position(
      assigned_ranks, kernel().mpi_manager.get_send_recv_count_target_data_per_rank() );

    const bool gather_completed = collocate_target_data_buffers_( tid, assigned_ranks, send_buffer_position );
    gather_completed_checker_.logical_and( tid, gather_completed );

    if ( gather_completed_checker_.all_true() )
    {
      set_complete_marker_target_data_( assigned_ranks, send_buffer_position );
    }
    kernel().connection_manager.save_source_table_entry_point( tid );
    kernel().get_omp_synchronization_construction_stopwatch().start();
#pragma omp barrier
    kernel().get_omp_synchronization_construction_stopwatch().stop();
    kernel().connection_manager.clean_source_table( tid );

#pragma omp master
    {
      sw_communicate_target_data_.start();
      kernel().mpi_manager.communicate_target_data_Alltoall( send_buffer_target_data_, recv_buffer_target_data_ );
      sw_communicate_target_data_.stop();
    }  // of omp master (no barriers!)
#pragma omp barrier

    const bool distribute_completed = distribute_target_data_buffers_( tid );
    gather_completed_checker_.logical_and( tid, distribute_completed );

    // resize mpi buffers, if necessary and allowed
    if ( gather_completed_checker_.any_false() and kernel().mpi_manager.adaptive_target_buffers() )
    {
#pragma omp master
      {
        buffer_size_target_data_has_changed_ = kernel().mpi_manager.increase_buffer_size_target_data();
      }
#pragma omp barrier
    }
  }  // of while

  kernel().connection_manager.clear_source_table( tid );
}

void
EventDeliveryManager::gather_target_data_compressed( const size_t tid )
{
  assert( not kernel().connection_manager.is_source_table_cleared() );

  // assume all threads have some work to do
  gather_completed_checker_.set_false( tid );
  assert( gather_completed_checker_.all_false() );

  const AssignedRanks assigned_ranks = kernel().vp_manager.get_assigned_ranks( tid );

  kernel().connection_manager.prepare_target_table( tid );

  while ( gather_completed_checker_.any_false() )
  {
    // assume this is the last gather round and change to false otherwise
    gather_completed_checker_.set_true( tid );

#pragma omp master
    {
      if ( kernel().mpi_manager.adaptive_target_buffers() and buffer_size_target_data_has_changed_ )
      {
        resize_send_recv_buffers_target_data();
      }
    }  // of omp master; no barrier
    kernel().get_omp_synchronization_construction_stopwatch().start();
#pragma omp barrier
    kernel().get_omp_synchronization_construction_stopwatch().stop();

    TargetSendBufferPosition send_buffer_position(
      assigned_ranks, kernel().mpi_manager.get_send_recv_count_target_data_per_rank() );

    const bool gather_completed =
      collocate_target_data_buffers_compressed_( tid, assigned_ranks, send_buffer_position );

    gather_completed_checker_.logical_and( tid, gather_completed );

    if ( gather_completed_checker_.all_true() )
    {
      set_complete_marker_target_data_( assigned_ranks, send_buffer_position );
    }

    kernel().get_omp_synchronization_construction_stopwatch().start();
#pragma omp barrier
    kernel().get_omp_synchronization_construction_stopwatch().stop();

#pragma omp master
    {
      sw_communicate_target_data_.start();
      kernel().mpi_manager.communicate_target_data_Alltoall( send_buffer_target_data_, recv_buffer_target_data_ );
      sw_communicate_target_data_.stop();
    }  // of omp master (no barrier)
#pragma omp barrier

    // Up to here, gather_completed_checker_ just has local info: has this thread been able to write
    // all data it is responsible for to buffers. Now combine with information on whether other ranks
    // have sent all their data. Note: All threads will return the same value for distribute_completed.
    const bool distribute_completed = distribute_target_data_buffers_( tid );
    gather_completed_checker_.logical_and( tid, distribute_completed );

    // resize mpi buffers, if necessary and allowed
    if ( gather_completed_checker_.any_false() and kernel().mpi_manager.adaptive_target_buffers() )
    {
#pragma omp master
      {
        buffer_size_target_data_has_changed_ = kernel().mpi_manager.increase_buffer_size_target_data();
      }  // of omp master (no barrier)
      kernel().get_omp_synchronization_construction_stopwatch().start();
#pragma omp barrier
      kernel().get_omp_synchronization_construction_stopwatch().stop();
    }

  }  // of while

  kernel().connection_manager.clear_source_table( tid );
}

bool
EventDeliveryManager::collocate_target_data_buffers_( const size_t tid,
  const AssignedRanks& assigned_ranks,
  TargetSendBufferPosition& send_buffer_position )
{
  size_t source_rank;
  TargetData next_target_data;
  bool valid_next_target_data;
  bool is_source_table_read = true;

  // no ranks to process for this thread
  if ( assigned_ranks.begin == assigned_ranks.end )
  {
    kernel().connection_manager.no_targets_to_process( tid );
    return is_source_table_read;
  }

  // reset markers
  for ( size_t rank = assigned_ranks.begin; rank < assigned_ranks.end; ++rank )
  {
    // reset last entry to avoid accidentally communicating done
    // marker
    send_buffer_target_data_[ send_buffer_position.end( rank ) - 1 ].reset_marker();
    // set first entry to invalid to avoid accidentally reading
    // uninitialized parts of the receive buffer
    send_buffer_target_data_[ send_buffer_position.begin( rank ) ].set_invalid_marker();
  }

  while ( true )
  {
    valid_next_target_data = kernel().connection_manager.get_next_target_data(
      tid, assigned_ranks.begin, assigned_ranks.end, source_rank, next_target_data );
    if ( valid_next_target_data )  // add valid entry to MPI buffer
    {
      if ( send_buffer_position.is_chunk_filled( source_rank ) )
      {
        // entry does not fit in this part of the MPI buffer any more,
        // so we need to reject it
        kernel().connection_manager.reject_last_target_data( tid );
        // after rejecting the last target, we need to save the
        // position to start at this point again next communication
        // round
        kernel().connection_manager.save_source_table_entry_point( tid );
        // we have just rejected an entry, so source table can not be
        // fully read
        is_source_table_read = false;
        if ( send_buffer_position.are_all_chunks_filled() )  // buffer is full
        {
          return is_source_table_read;
        }
        else
        {
          continue;
        }
      }
      else
      {
        send_buffer_target_data_[ send_buffer_position.idx( source_rank ) ] = next_target_data;
        send_buffer_position.increase( source_rank );
      }
    }
    else  // all connections have been processed
    {
      // mark end of valid data for each rank
      for ( size_t rank = assigned_ranks.begin; rank < assigned_ranks.end; ++rank )
      {
        if ( send_buffer_position.idx( rank ) > send_buffer_position.begin( rank ) )
        {
          send_buffer_target_data_[ send_buffer_position.idx( rank ) - 1 ].set_end_marker();
        }
        else
        {
          send_buffer_target_data_[ send_buffer_position.begin( rank ) ].set_invalid_marker();
        }
      }
      return is_source_table_read;
    }  // of else
  }  // of while(true)
}

bool
EventDeliveryManager::collocate_target_data_buffers_compressed_( const size_t tid,
  const AssignedRanks& assigned_ranks,
  TargetSendBufferPosition& send_buffer_position )
{
  // no ranks to process for this thread
  if ( assigned_ranks.begin == assigned_ranks.end )
  {
    return true;
  }

  // reset markers
  for ( size_t rank = assigned_ranks.begin; rank < assigned_ranks.end; ++rank )
  {
    // reset last entry to avoid accidentally communicating done
    // marker
    send_buffer_target_data_[ send_buffer_position.end( rank ) - 1 ].reset_marker();
    // set first entry to invalid to avoid accidentally reading
    // uninitialized parts of the receive buffer
    send_buffer_target_data_[ send_buffer_position.begin( rank ) ].set_invalid_marker();
  }

  const bool is_source_table_read = kernel().connection_manager.fill_target_buffer(
    tid, assigned_ranks.begin, assigned_ranks.end, send_buffer_target_data_, send_buffer_position );

  return is_source_table_read;
}


void
EventDeliveryManager::set_complete_marker_target_data_( const AssignedRanks& assigned_ranks,
  const TargetSendBufferPosition& send_buffer_position )
{
  for ( size_t rank = assigned_ranks.begin; rank < assigned_ranks.end; ++rank )
  {
    const size_t idx = send_buffer_position.end( rank ) - 1;
    send_buffer_target_data_[ idx ].set_complete_marker();
  }
}

bool
EventDeliveryManager::distribute_target_data_buffers_( const size_t tid )
{
  bool are_others_completed = true;
  const unsigned int send_recv_count_target_data_per_rank =
    kernel().mpi_manager.get_send_recv_count_target_data_per_rank();

  for ( size_t rank = 0; rank < kernel().mpi_manager.get_num_processes(); ++rank )
  {
    // Check last entry for completed marker
    if ( not recv_buffer_target_data_[ ( rank + 1 ) * send_recv_count_target_data_per_rank - 1 ].is_complete_marker() )
    {
      are_others_completed = false;
    }

    // Were any targets sent by this rank?
    if ( recv_buffer_target_data_[ rank * send_recv_count_target_data_per_rank ].is_invalid_marker() )
    {
      continue;
    }

    for ( unsigned int i = 0; i < send_recv_count_target_data_per_rank; ++i )
    {
      const TargetData& target_data = recv_buffer_target_data_[ rank * send_recv_count_target_data_per_rank + i ];
      if ( target_data.get_source_tid() == tid )
      {
        kernel().connection_manager.add_target( tid, rank, target_data );
      }

      // Is this the last target from this rank?
      if ( target_data.is_end_marker() )
      {
        break;
      }
    }
  }

  return are_others_completed;
}

#ifdef CYCLE_TIMERS
Stopwatch< StopwatchGranularity::Detailed, StopwatchParallelism::MasterOnly >
EventDeliveryManager::get_sw_communicate_spike_data() const
{
  return sw_communicate_spike_data_;
}

size_t
EventDeliveryManager::get_local_spike_counter() const
{
  return std::accumulate( local_spike_counter_.begin(), local_spike_counter_.end(), 0 );
}
#endif

void
EventDeliveryManager::configure_deferred_delivery( const bool single_cycle_barrier )
{
  ConnectionManager& cm = kernel().connection_manager;
  // with all delays at most min_delay, every connection is due in the next cycle and nothing can be deferred
  deferred_delivery_active_ = deferred_spike_delivery_ and direct_spike_delivery_ and single_cycle_barrier
    and cm.use_compressed_spikes() and cm.has_primary_connections() and cm.get_max_delay() > cm.get_min_delay();
}

void
EventDeliveryManager::invalidate_deferred_tables()
{
  for ( DeferredThread_& dt : deferred_ )
  {
    dt.tables_valid_ = false;
  }
}

void
EventDeliveryManager::prepare_deferred_delivery( const size_t tid )
{
  DeferredThread_& dt = deferred_[ tid ];
  assert( dt.fifo_.empty() );
  dt.active_ = false;
  // Thread 0 does not defer. At the barrier it waits for the groups and then exchanges the spikes with the other
  // processes, so it has no idle time in which to complete deferred entries; it would complete them before its next
  // update, on the path to the next barrier. With a single thread per process, the deferral therefore has no effect.
  if ( not deferred_delivery_active_ or tid == 0 )
  {
    return;
  }

  ConnectionManager& conn_manager = kernel().connection_manager;
  const std::vector< ConnectorModel* >& cm = kernel().model_manager.get_connection_models( tid );
  const size_t num_syn = cm.size();
  std::vector< char > deferrable( num_syn, 0 );
  for ( synindex syn_id = 0; syn_id < num_syn; ++syn_id )
  {
    if ( conn_manager.supports_deferred_delivery( tid, syn_id, cm ) )
    {
      deferrable[ syn_id ] = 1;
    }
    else if ( conn_manager.has_direct_target( tid, syn_id ) )
    {
      return;  // a target with direct delivery also receives through a synapse type without it: deliver as before
    }
  }

  const size_t status_changes = conn_manager.get_synapse_status_changes();
  // New connections can make a synapse type deferrable before the connection infrastructure is rebuilt: the first
  // delivery of a simulation still uses the old infrastructure.
  if ( not dt.tables_valid_ or dt.status_changes_ != status_changes or dt.deferrable_ != deferrable )
  {
    dt.deferrable_ = std::move( deferrable );
    constexpr long limit = std::numeric_limits< unsigned short >::max();
    dt.delays_of_.assign( num_syn, {} );
    for ( synindex syn_id = 0; syn_id < num_syn; ++syn_id )
    {
      if ( not dt.deferrable_[ syn_id ] )
      {
        continue;
      }
      auto& table = dt.delays_of_[ syn_id ];
      table.assign( conn_manager.get_num_compressed_spike_data( tid, syn_id ), { 0, 0 } );
      for ( size_t idx = 0; idx < table.size(); ++idx )
      {
        const size_t lcid = conn_manager.get_compressed_spike_data_lcid( tid, syn_id, idx );
        if ( lcid != invalid_lcid )
        {
          const auto [ d_min, d_max ] = conn_manager.segment_delay_range( tid, syn_id, lcid );
          table[ idx ] = { static_cast< unsigned short >( std::min( d_min, limit ) ),
            static_cast< unsigned short >( std::min( d_max, limit ) ) };  // saturated, see delays_of_
        }
      }
    }
    dt.device_delay_ = conn_manager.min_delay_from_spike_devices( tid );

    // share of the sources with targets on the thread whose spikes need no visit before the update: no connection due
    // in the next cycle (smallest delay at least 2 min_delay) and none at or beyond the cap
    const long min_delay = conn_manager.get_min_delay();
    size_t sources = 0;
    size_t skippable = 0;
    for ( const auto& table : dt.delays_of_ )
    {
      for ( const auto& [ d_min, d_max ] : table )
      {
        if ( d_min > 0 )
        {
          ++sources;
          skippable += d_min >= 2 * min_delay and d_max < dt.device_delay_;
        }
      }
    }
    dt.skippable_share_ = sources > 0 ? static_cast< double >( skippable ) / sources : 0.0;
    dt.tables_valid_ = true;
    dt.status_changes_ = status_changes;
  }
  dt.head_ = 0;
  // Deferral pays only if most spike entries need no visit before the update; otherwise the entries are visited twice
  // (measured 2026-11-16, PD14 on Intel Xeon 6980P, one process of 256 threads: with DC input, share about 0.85, 15 %
  // faster; with Poisson generators of delay 1.5 ms, share about 0, 6 % slower).
  dt.active_ = dt.skippable_share_ >= 0.5;
}

void
EventDeliveryManager::deliver_deferred_window_( const size_t tid, DeferredEntry_& entry, const long hi )
{
  DeferredThread_& dt = deferred_[ tid ];
  ConnectionManager& conn_manager = kernel().connection_manager;
  const std::vector< ConnectorModel* >& cm = kernel().model_manager.get_connection_models( tid );
  if ( entry.lcid_ == invalid_lcid )
  {
    entry.lcid_ = conn_manager.get_compressed_spike_data_lcid( tid, entry.syn_id_, entry.idx_ );
    assert( entry.lcid_ != invalid_lcid );
  }
  SpikeEvent se;
  se.set_stamp( Time::step( entry.stamp_ ) );
  se.set_offset( entry.offset_ );
  se.set_sender_node_id_info( tid, entry.syn_id_, entry.lcid_ );
  if ( not entry.deferrable_ )
  {
    // regular delivery of the whole segment, in the first visit, before the update
    assert( entry.done_below_ == LONG_MIN );
    conn_manager.send( tid, entry.syn_id_, entry.lcid_, cm, se );
    entry.done_below_ = LONG_MAX;
    entry.next_due_ = LONG_MAX;
    return;
  }
  const bool first_pass = entry.done_below_ == LONG_MIN;
  const long upto = std::min( hi, entry.cap_ );
  DeliveryWindow window { dt.moduli_, dt.origin_steps_, entry.done_below_, upto, entry.cap_, first_pass, 0 };
  conn_manager.send_window( tid, entry.syn_id_, entry.lcid_, cm, se, window );
  entry.done_below_ = upto;
  entry.next_due_ = upto == entry.cap_ ? LONG_MAX : window.next_due_;
}

void
EventDeliveryManager::deliver_deferred_batch_( const size_t tid, const size_t begin, const size_t end, const long hi )
{
  DeferredThread_& dt = deferred_[ tid ];
  ConnectionManager& conn_manager = kernel().connection_manager;
  constexpr size_t BATCH = 8;
  size_t selected[ BATCH ];
  size_t k = begin;
  while ( k < end )
  {
    size_t n = 0;
    for ( ; k < end and n < BATCH; ++k )
    {
      if ( dt.fifo_[ k ].next_due_ < hi )
      {
        selected[ n++ ] = k;
      }
    }
    for ( size_t j = 0; j < n; ++j )
    {
      const DeferredEntry_& entry = dt.fifo_[ selected[ j ] ];
      if ( entry.lcid_ == invalid_lcid )
      {
        conn_manager.prefetch_compressed_spike_data_entry( tid, entry.syn_id_, entry.idx_ );
      }
    }
    for ( size_t j = 0; j < n; ++j )
    {
      DeferredEntry_& entry = dt.fifo_[ selected[ j ] ];
      if ( entry.lcid_ == invalid_lcid )
      {
        entry.lcid_ = conn_manager.get_compressed_spike_data_lcid( tid, entry.syn_id_, entry.idx_ );
      }
      conn_manager.prefetch_connection( tid, entry.syn_id_, entry.lcid_ );
    }
    for ( size_t j = 0; j < n; ++j )
    {
      deliver_deferred_window_( tid, dt.fifo_[ selected[ j ] ], hi );
    }
  }
}

void
EventDeliveryManager::deliver_events_deferred_( const size_t tid )
{
  // deliver only at beginning of time slice
  if ( kernel().simulation_manager.get_from_step() > 0 )
  {
    return;
  }

  DeferredThread_& dt = deferred_[ tid ];
  ConnectionManager& conn_manager = kernel().connection_manager;
  const long min_delay = conn_manager.get_min_delay();

  // time base of this cycle, valid while the thread delivers at the barrier
  dt.moduli_ = get_moduli_data();
  dt.origin_steps_ = kernel().simulation_manager.get_slice_origin().get_steps();
  dt.fifo_.erase( dt.fifo_.begin(), dt.fifo_.begin() + dt.head_ );
  dt.head_ = 0;

  const long hi = dt.origin_steps_ + min_delay;  // connections arriving before hi are due in this cycle
  // connections arriving from cap on may meet spikes of devices sent in this update and are delivered now as well
  const long cap = dt.device_delay_ == LONG_MAX ? LONG_MAX : dt.origin_steps_ + dt.device_delay_;
  // the spikes were emitted in the previous slice: stamp of lag l as prepared_timestamps in deliver_events_()
  const long stamp0 = dt.origin_steps_ + 1 - min_delay;

  // the entries still open from the previous cycle are completed
  deliver_deferred_batch_( tid, 0, dt.fifo_.size(), LONG_MAX );
  dt.head_ = dt.fifo_.size();
  const size_t first_new = dt.fifo_.size();

  // new entries, in the order of the regular delivery
  const auto append = [ & ]( const auto& spike_data )
  {
    const synindex syn_id = spike_data.get_syn_id();
    const size_t idx = spike_data.get_lcid();  // for compressed spikes, the row in the compressed spike data
    const long stamp = stamp0 + spike_data.get_lag();
    if ( dt.deferrable_[ syn_id ] )
    {
      const auto [ d_min, d_max ] = dt.delays_of_[ syn_id ][ idx ];
      if ( d_min > 0 )
      {
        assert( not spike_data.is_flush_event() );
        // the first visit is due now if a connection arrives in this cycle or at or beyond the cap; a saturated
        // largest delay counts as beyond the cap (see delays_of_)
        constexpr unsigned short saturated = std::numeric_limits< unsigned short >::max();
        const bool reaches_cap = d_max == saturated or stamp - 1 + d_max >= cap;
        const long next_due = reaches_cap ? LONG_MIN : stamp - 1 + d_min;
        dt.fifo_.push_back(
          { syn_id, idx, invalid_lcid, stamp, spike_data.get_offset(), LONG_MIN, next_due, cap, true } );
      }
    }
    else if ( const size_t lcid = conn_manager.get_compressed_spike_data_lcid( tid, syn_id, idx );
      lcid != invalid_lcid )
    {
      dt.fifo_.push_back( { syn_id, idx, lcid, stamp, spike_data.get_offset(), LONG_MIN, LONG_MIN, cap, false } );
    }
  };

  if ( use_group_collocation() and kernel().mpi_manager.get_num_processes() == 1 )
  {
#if defined( __GNUC__ ) || defined( __clang__ )
    // as in deliver_events_from_groups_(): request the lines of all group buffers at once
    for ( const auto& group : group_buffers_ )
    {
      const char* data = reinterpret_cast< const char* >( group.spikes_[ 0 ].data() );
      const size_t bytes = group.spikes_[ 0 ].size() * sizeof( SpikeData );
      for ( size_t offset = 0; offset < bytes; offset += 64 )
      {
        __builtin_prefetch( data + offset );
      }
    }
#endif
    for ( const auto& group : group_buffers_ )
    {
      for ( const SpikeData& spike_data : group.spikes_[ 0 ] )
      {
        append( spike_data );
      }
    }
  }
  else
  {
    const size_t per_rank = kernel().mpi_manager.get_send_recv_count_spike_data_per_rank();
    const auto append_buffer = [ & ]( const auto& recv_buffer )
    {
      for ( size_t rank = 0; rank < kernel().mpi_manager.get_num_processes(); ++rank )
      {
        if ( recv_buffer[ rank * per_rank ].is_invalid_marker() )
        {
          continue;
        }
        for ( size_t i = 0; i < per_rank; ++i )
        {
          const auto& spike_data = recv_buffer[ rank * per_rank + i ];
          append( spike_data );
          if ( spike_data.is_end_marker() )
          {
            break;
          }
        }
      }
    };
    if ( off_grid_spiking_ )
    {
      append_buffer( recv_buffer_off_grid_spike_data_ );
    }
    else
    {
      append_buffer( recv_buffer_spike_data_ );
    }
  }

  deliver_deferred_batch_( tid, first_new, dt.fifo_.size(), hi );
}

bool
EventDeliveryManager::deliver_deferred_one( const size_t tid )
{
  DeferredThread_& dt = deferred_[ tid ];
  if ( dt.head_ == dt.fifo_.size() )
  {
    return false;
  }
  ConnectionManager& conn_manager = kernel().connection_manager;
  // pipeline over the next entries: the look-up four entries ahead is prefetched, the entry two ahead is looked up and
  // its first connection prefetched
  constexpr size_t AHEAD_LOOKUP = 4;
  constexpr size_t AHEAD_CONNECTION = 2;
  if ( dt.head_ + AHEAD_LOOKUP < dt.fifo_.size() )
  {
    const DeferredEntry_& ahead = dt.fifo_[ dt.head_ + AHEAD_LOOKUP ];
    if ( ahead.lcid_ == invalid_lcid )
    {
      conn_manager.prefetch_compressed_spike_data_entry( tid, ahead.syn_id_, ahead.idx_ );
    }
  }
  if ( dt.head_ + AHEAD_CONNECTION < dt.fifo_.size() )
  {
    DeferredEntry_& ahead = dt.fifo_[ dt.head_ + AHEAD_CONNECTION ];
    if ( ahead.lcid_ == invalid_lcid )
    {
      ahead.lcid_ = conn_manager.get_compressed_spike_data_lcid( tid, ahead.syn_id_, ahead.idx_ );
    }
    conn_manager.prefetch_connection( tid, ahead.syn_id_, ahead.lcid_ );
  }
  DeferredEntry_& entry = dt.fifo_[ dt.head_ ];
  if ( entry.next_due_ != LONG_MAX )
  {
    deliver_deferred_window_( tid, entry, LONG_MAX );
  }
  ++dt.head_;
  return true;
}

void
EventDeliveryManager::finish_deferred_delivery( const size_t tid )
{
  DeferredThread_& dt = deferred_[ tid ];
  if ( not dt.active_ )
  {
    return;
  }
  // the clock may have advanced since the last delivery
  dt.moduli_ = get_moduli_data();
  dt.origin_steps_ = kernel().simulation_manager.get_slice_origin().get_steps();
  deliver_deferred_batch_( tid, dt.head_, dt.fifo_.size(), LONG_MAX );
  dt.fifo_.clear();
  dt.head_ = 0;
}

}  // of namespace nest
