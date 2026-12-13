// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Test-only, in-process SOCK_SEQPACKET shim. The production library is unchanged.
// Exercises packet boundaries and real receiver/task threads without OS sockets.
#include <sys/socket.h>
#include <sys/un.h>
#include <poll.h>
#include <unistd.h>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <cstring>
#include <vector>
#include <algorithm>
namespace {
struct Endpoint { std::deque<std::vector<char>> packets; std::weak_ptr<Endpoint> peer; bool closed=false; int accepted=-1; };
std::mutex mutex;
std::condition_variable changed;
std::map<int,std::shared_ptr<Endpoint>> endpoints;
std::map<std::string,int> paths;
int next_fd=10000;
int create() {const auto fd=next_fd++;endpoints[fd]=std::make_shared<Endpoint>();return fd;}
auto endpoint(int fd) {auto it=endpoints.find(fd);return it==endpoints.end()?std::shared_ptr<Endpoint>{}:it->second;}
}
extern "C" {
int socket(int,int,int) noexcept {std::lock_guard lock(mutex);return create();}
int bind(int fd,const sockaddr* address,socklen_t) noexcept {std::lock_guard lock(mutex);auto path=reinterpret_cast<const sockaddr_un*>(address)->sun_path;paths[path]=fd;return 0;}
int listen(int,int) noexcept {return 0;}
int connect(int fd,const sockaddr* address,socklen_t) noexcept {
 std::lock_guard lock(mutex);auto it=paths.find(reinterpret_cast<const sockaddr_un*>(address)->sun_path);
 if(it==paths.end()) {errno=ENOENT;return -1;}auto listener=endpoint(it->second);if(!listener){errno=ECONNREFUSED;return -1;}
 int other=create();auto a=endpoint(fd),b=endpoint(other);a->peer=b;b->peer=a;listener->accepted=other;changed.notify_all();return 0;
}
int accept4(int fd,sockaddr*,socklen_t*,int) {
 std::unique_lock lock(mutex);auto listener=endpoint(fd);if(!listener){errno=EBADF;return -1;}
 changed.wait(lock,[&]{return listener->accepted>=0||listener->closed;});return listener->accepted;
}
ssize_t send(int fd,const void* data,size_t size,int) {
 std::lock_guard lock(mutex);auto e=endpoint(fd);auto peer=e?e->peer.lock():nullptr;
 if(!peer||peer->closed||e->closed){errno=EPIPE;return -1;}
 peer->packets.emplace_back(static_cast<const char*>(data),static_cast<const char*>(data)+size);changed.notify_all();return size;
}
ssize_t recvmsg(int fd,msghdr* message,int) {
 std::lock_guard lock(mutex);auto e=endpoint(fd);if(!e){errno=EBADF;return -1;}
 if(e->packets.empty()){if(e->closed)return 0;errno=EAGAIN;return -1;}
 auto packet=std::move(e->packets.front());e->packets.pop_front();size_t count=0;
 for(size_t i=0;i<message->msg_iovlen;++i){auto& v=message->msg_iov[i];const auto n=std::min(v.iov_len,packet.size()-count);std::memcpy(v.iov_base,packet.data()+count,n);count+=n;}
 message->msg_flags=count<packet.size()?MSG_TRUNC:0;return count;
}
ssize_t recv(int fd,void* data,size_t size,int flags) {iovec v{data,size};msghdr m{};m.msg_iov=&v;m.msg_iovlen=1;return recvmsg(fd,&m,flags);}
int poll(pollfd* list,nfds_t count,int timeout) {
 std::unique_lock lock(mutex);
 auto update=[&]{int n=0;for(nfds_t i=0;i<count;++i){auto e=endpoint(list[i].fd);list[i].revents=!e?POLLNVAL:e->closed?POLLHUP:!e->packets.empty()?POLLIN:0;if(list[i].revents)++n;}return n;};
 if(!update())changed.wait_for(lock,std::chrono::milliseconds(timeout),[&]{return update()>0;});return update();
}
int shutdown(int fd,int) noexcept {std::lock_guard lock(mutex);auto e=endpoint(fd);if(!e){errno=EBADF;return -1;}e->closed=true;if(auto peer=e->peer.lock())peer->closed=true;changed.notify_all();return 0;}
int close(int fd) {std::lock_guard lock(mutex);auto e=endpoint(fd);if(e){e->closed=true;endpoints.erase(fd);changed.notify_all();return 0;}return 0;}
}
