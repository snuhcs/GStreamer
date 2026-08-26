//
//  RlgrHandler.hpp
//  3d-gaussian-streaming-client
//
//  Created by Kyungjin Lee on 7/29/24.
//
#ifndef RLGR_HANDLER_H
#define RLGR_HANDLER_H

#include <stdio.h>
#include <stdint.h>
#include <vector>

#define LEAST8_BITS         (sizeof(uint_least8_t)*8)
#define MASK(k)             ((((uint64_t) 0x1)<<(k))-1)

#ifndef UINT_LEAST8_MAX
# define UINT_LEAST8_MAX    MASK(LEAST8_BITS)
#endif
#ifndef UINT64_MAX
# define UINT64_MAX        ((uint64_t) -1)
#endif

// Parameters of the RLGR coder/decoder
#define    L   4
#define    U0  3
#define    D0  1
#define    U1  2
#define    D1  1

class RlgrHandler
{
private:
    uint64_t        data;
    uint_least8_t   bits;
    uint64_t        filesize;
    void            flush();
    void            fill();

    std::vector<uint8_t> buffer;
    size_t bufferPos;

public:
    RlgrHandler();
    ~RlgrHandler() = default;

    uint64_t file_size() {return this->filesize;}

    uint8_t* getBuffer() { return buffer.data(); }
    size_t getBufferSize() { return buffer.size(); }
    void setBuffer(uint8_t* data, size_t s){
        buffer.resize(s);
        for(int i= 0 ; i < s ; i++) buffer[i] = data[i];
       
    }

    /* Checks whether the end-of-File has been reached.
     *
     * Returns:
     * 1, when at end-of-buffer
     * 0, otherwise
     */
    uint_least8_t eof();

    /* Reads "bits" bits from stream. If the number of bits is not
     * specified it is assumed to be 1
     */
    uint_least8_t read();
    uint64_t read(uint_least8_t bits);

    /* Writes "data" to stream using "bits" bits. If the number of bits is
     * not specified it is assumed to be 1
     */
    void write(uint_least8_t data);
    void write(uint64_t data, uint_least8_t bits);

    /* Functions similar to fread and fwrite
     *
     * Writes/Reads an array of count elements, each one with a size of
     * "size" bytes, from the block of memory pointed by "ptr" to the
     * current position in the stream.
     */
    void read(void *ptr, size_t size, size_t count);
    void write(void *ptr, size_t size, size_t count);

    /* Reads/Writes an integer using Golomb-Rice coding with "bits" bits
     */
    uint64_t grRead(uint_least8_t bits);
    void grWrite(uint64_t data, uint_least8_t bits);

    /* Reads/Writes a sequence of integers using Run Length Golomb-Rice
     * coding
     *
     * INPUTS:
     *    seq:        the sequence to be written/read
     *    N:            number of elements on the sequence
     *    flagSigned:    1, when the sequence may contain positive and negative numbers
     *                0, when the sequence contains only non-negative numbers
     */
    void rlgrRead(int64_t *seq, size_t N, uint_least8_t flagSigned=1);
    void rlgrWrite(int64_t *seq, size_t N, uint_least8_t flagSigned=1);
};

uint64_t _s2u(int64_t val);
int64_t _u2s(uint64_t val);

#endif // RLGR_HANDLER_H
